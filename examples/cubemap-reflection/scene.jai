// Scene resources, four inline render stages and the two-pass frame, mirroring scene.ts.

#import "Basic";
#import "Math";
#import "Window_Type";
#import "Extensions/WebGPU";
support :: #import "Example_Support";

#load "dataTypes.jai";
#load "helpers.jai";
#load "cubemap.jai";
#load "icosphere.jai";

CLEAR_COLOR :: WGPUColor.{ r = 0.1, g = 0.1, b = 0.1, a = 1.0 };
CUBE_VERTEX_COUNT :: 36;

Scene_Options :: struct {
    subdivisions := 2;
    smooth := false;
    environment := "city";
    ambient := Vector3.{ 0.1, 0.1, 0.1 };
    diffuse := Vector3.{ 0.3, 0.3, 0.3 };
    specular := Vector3.{ 0.8, 0.8, 0.8 };
    shininess := 32.0;
    reflectivity := 0.7;
}

Scene :: struct {
    root: tgpu.Root;
    instance: WGPUInstance;
    canvas: tgpu.Canvas_Context;
    has_canvas: bool;

    camera: support.Orbit_Camera;
    camera_uniform: tgpu.Typed_Uniform(Camera);
    light_uniform: tgpu.Typed_Uniform(DirectionalLight);
    material_uniform: tgpu.Typed_Uniform(Material);
    last_camera: Camera;
    camera_valid: bool;

    render_layout: tgpu.Shared_Bind_Group_Layout;
    texture_layout: tgpu.Shared_Bind_Group_Layout;
    render_group: tgpu.BindGroup;
    sampler: tgpu.Sampler;
    cubemap: Cubemap;
    pending_environment: Cubemap_Load;
    has_pending_environment: bool;
    requested_environment: string;
    has_environment_request: bool;

    generator: Icosphere_Generator;
    sphere: tgpu.Mutable(ComputeVertex);
    sphere_count: s64;
    effective_level: s64;
    subdivisions: s64;
    smooth: bool;
    cube_buffer: tgpu.Buffer;

    skybox_pipeline: tgpu.Bound_Render_Pipeline;
    sphere_pipeline: tgpu.Bound_Render_Pipeline;
    skybox_state: tgpu.Draw_State;
    sphere_state: tgpu.Draw_State;

    material: Material;
    frame_width, frame_height: s32;
    frames: u64;
    camera_writes: u64;
    material_writes: u64;
    face_uploads: u64;
}

init_root :: (scene: *Scene, instance: WGPUInstance, device: WGPUDevice) -> bool {
    scene.* = .{};
    scene.instance = instance;

    root, root_ok := tgpu.initFromDevice(device);
    if !root_ok return false;
    scene.root = root;

    return true;
}

attach_canvas :: (scene: *Scene, window: Window_Type, surface: WGPUSurface,
                  adapter: WGPUAdapter) -> bool {
    canvas, canvas_ok := tgpu.configureContext(*scene.root, .{
        window = window,
        surface = surface,
        adapter = adapter,
        alpha_mode = .Premultiplied,
    });
    if !canvas_ok return false;

    scene.canvas = canvas;
    scene.has_canvas = true;
    return true;
}

init_resources :: (scene: *Scene, options: Scene_Options,
                   color_format: WGPUTextureFormat, aspect: float) -> bool {
    scene.camera = support.orbit_start(xyz(0, 1, 5), xyz(0, 0, 0),
                                       ifx aspect > 0 then aspect else 1,
                                       .{ min_radius = 3, max_radius = 100, far = 10000 });

    limits: WGPULimits;

    if wgpuDeviceGetLimits(scene.root.device, *limits) != .Success {
        log_error("cubemap-reflection: could not query device limits");
        return false;
    }

    max_bytes := min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);

    if !init_icosphere_generator(*scene.generator, *scene.root, scene.instance, max_bytes) return false;

    scene.smooth = options.smooth;
    scene.subdivisions = options.subdivisions;

    generated, effective, generated_ok := icosphere_generate(*scene.generator, options.subdivisions,
                                                             options.smooth);
    if !generated_ok return false;
    scene.sphere = generated;
    scene.sphere_count = generated.count;
    scene.effective_level = effective;

    cube_vertices_data := cube_vertices();
    defer array_free(cube_vertices_data);

    buffer_ok: bool;
    scene.cube_buffer, buffer_ok = tgpu.createBuffer(*scene.root,
                                                     tgpu.Schema.{ stride = CUBE_VERTEX_STRIDE, align = 16 },
                                                     cube_vertices_data, .Vertex | .CopyDst);
    if !buffer_ok return false;

    camera_initial := Camera.{
        view = support.orbit_view(scene.camera),
        projection = scene.camera.projection,
        position = .{ 0, 1, 5, 1 },
    };

    scene.camera_uniform, buffer_ok = tgpu.createUniform(*scene.root, Camera, camera_initial,
                                                         camera_record());
    if !buffer_ok return false;
    scene.last_camera = camera_initial;
    scene.camera_valid = true;

    scene.light_uniform, buffer_ok = tgpu.createUniform(*scene.root, DirectionalLight, .{
        direction = .{ 1, 1, 5 },
        pad_direction = 0,
        color = .{ 1, 1, 1 },
        intensity = 1,
    }, light_record());
    if !buffer_ok return false;

    scene.material = .{
        ambient = options.ambient,
        pad_ambient = 0,
        diffuse = options.diffuse,
        pad_diffuse = 0,
        specular = options.specular,
        shininess = options.shininess,
        reflectivity = options.reflectivity,
        pad_tail0 = 0,
        pad_tail1 = 0,
        pad_tail2 = 0,
    };
    scene.material_uniform, buffer_ok = tgpu.createUniform(*scene.root, Material, scene.material,
                                                           material_record());
    if !buffer_ok return false;

    scene.render_layout, buffer_ok = tgpu.bindGroupLayout(*scene.root, tgpu.Uniform_Binding.[
        tgpu.uniformBinding("camera", Camera, camera_record(), .Vertex | .Fragment),
        tgpu.uniformBinding("light", DirectionalLight, light_record(), .Fragment),
        tgpu.uniformBinding("material", Material, material_record(), .Fragment),
    ]);
    if !buffer_ok return false;

    scene.texture_layout, buffer_ok = tgpu.bindGroupLayout(*scene.root, tgpu.Uniform_Binding.[
        tgpu.textureCubeBinding("cubemap", .Fragment),
        tgpu.filteringSamplerBinding("texSampler", .Fragment),
    ]);
    if !buffer_ok return false;

    scene.render_group, buffer_ok = tgpu.createBindGroup(*scene.root, scene.render_layout, .[
        tgpu.namedEntry("camera", scene.camera_uniform),
        tgpu.namedEntry("light", scene.light_uniform),
        tgpu.namedEntry("material", scene.material_uniform),
    ]);
    if !buffer_ok return false;

    scene.sampler, buffer_ok = tgpu.createSampler(*scene.root, .{
        mag_filter = .Linear,
        min_filter = .Linear,
        mipmap_filter = .Linear,
    });
    if !buffer_ok return false;

    wgpuDevicePushErrorScope(scene.root.device, .Validation);
    wgpuDevicePushErrorScope(scene.root.device, .OutOfMemory);
    cubemap, loaded := load_cubemap(*scene.root, *scene.texture_layout, scene.sampler,
                                    options.environment);
    oom_error, oom_message := webgpu_pop_error_scope(scene.instance, scene.root.device);
    validation_error, validation_message := webgpu_pop_error_scope(scene.instance,
                                                                   scene.root.device);

    if !loaded || oom_error != .NoError || validation_error != .NoError {
        log_error("cubemap-reflection: could not load '%': % % / % %", options.environment,
                  oom_error, oom_message, validation_error, validation_message);
        if loaded release_cubemap(*cubemap);
        return false;
    }

    scene.cubemap = cubemap;
    scene.face_uploads += CUBEMAP_LAYER_COUNT;

    if !create_pipelines(scene, color_format) return false;
    if !build_states(scene) return false;

    return true;
}

// Two pipelines over shared group layouts: the skybox (front faces) and the reflected sphere
// (back faces).
create_pipelines :: (scene: *Scene, color_format: WGPUTextureFormat) -> bool {
    wgpuDevicePushErrorScope(scene.root.device, .Validation);
    wgpuDevicePushErrorScope(scene.root.device, .OutOfMemory);

    skybox, skybox_ok := make_skybox_pipeline(scene, color_format);
    sphere: tgpu.Bound_Render_Pipeline;
    sphere_ok := false;
    if skybox_ok sphere, sphere_ok = make_sphere_pipeline(scene, color_format);

    oom_error, oom_message := webgpu_pop_error_scope(scene.instance, scene.root.device);
    validation_error, validation_message := webgpu_pop_error_scope(scene.instance,
                                                                   scene.root.device);

    if !skybox_ok || !sphere_ok || oom_error != .NoError || validation_error != .NoError {
        log_error("cubemap-reflection: pipeline pair failed: % % / % %", oom_error, oom_message,
                  validation_error, validation_message);
        if skybox_ok tgpu.release(*skybox);
        if sphere_ok tgpu.release(*sphere);
        return false;
    }

    scene.skybox_pipeline = skybox;
    scene.sphere_pipeline = sphere;
    return true;
}

make_skybox_pipeline :: (scene: *Scene, color_format: WGPUTextureFormat) ->
        pipeline: tgpu.Bound_Render_Pipeline, success: bool {
    vertex_source := compose_stage_source(scene, .Vertex, SKYBOX_VERTEX_WGSL);
    defer free(vertex_source);
    fragment_source := compose_stage_source(scene, .Fragment, SKYBOX_FRAGMENT_WGSL);
    defer free(fragment_source);

    layouts: [2] WGPUBindGroupLayout = .[
        scene.render_layout.native_layout,
        scene.texture_layout.native_layout,
    ];

    return tgpu.createRenderPipeline(*scene.root, .{
        attribs = .{
            schema = tgpu.Schema.{ stride = CUBE_VERTEX_STRIDE, align = 16 },
            attributes = CUBE_VERTEX_ATTRIBUTES,
        },
        vertex = tgpu.vertexFn(vertex_source, "sky_vs"),
        fragment = tgpu.fragmentFn(fragment_source, "sky_fs"),
        targets = .{ format = color_format },
        cull_mode = .Front,
        bind_group_layouts = layouts,
    });
}

make_sphere_pipeline :: (scene: *Scene, color_format: WGPUTextureFormat) ->
        pipeline: tgpu.Bound_Render_Pipeline, success: bool {
    vertex_source := compose_stage_source(scene, .Vertex, SPHERE_VERTEX_WGSL);
    defer free(vertex_source);
    fragment_source := compose_stage_source(scene, .Fragment, SPHERE_FRAGMENT_WGSL);
    defer free(fragment_source);

    layouts: [2] WGPUBindGroupLayout = .[
        scene.render_layout.native_layout,
        scene.texture_layout.native_layout,
    ];

    return tgpu.createRenderPipeline(*scene.root, .{
        attribs = .{
            schema = tgpu.Schema.{ stride = 16, align = 8 },
            attributes = SPHERE_VERTEX_ATTRIBUTES,
        },
        vertex = tgpu.vertexFn(vertex_source, "sphere_vs"),
        fragment = tgpu.fragmentFn(fragment_source, "sphere_fs"),
        targets = .{ format = color_format },
        cull_mode = .Back,
        bind_group_layouts = layouts,
    });
}

compose_stage_source :: (scene: *Scene, stage: WGPUShaderStage, body: string) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    declarations: [2] string = .[
        tgpu.sharedLayoutWGSL(*scene.render_layout, 0, stage),
        tgpu.sharedLayoutWGSL(*scene.texture_layout, 1, stage),
    ];

    for declaration: declarations {
        append(*builder, declaration);
        append(*builder, "\n");
        free(declaration);
    }

    append(*builder, body);
    return builder_to_string(*builder);
}

build_states :: (scene: *Scene) -> bool {
    skybox := tgpu.withBindGroup(tgpu.Draw_State.{ pipeline = scene.skybox_pipeline }, 0,
                                 scene.render_group);
    skybox = tgpu.withBindGroup(skybox, 1, scene.cubemap.group);
    skybox = tgpu.withVertexBuffer(skybox, 0, scene.cube_buffer);

    sphere := tgpu.withBindGroup(tgpu.Draw_State.{ pipeline = scene.sphere_pipeline }, 0,
                                 scene.render_group);
    sphere = tgpu.withBindGroup(sphere, 1, scene.cubemap.group);
    sphere = tgpu.withVertexBuffer(sphere, 0, scene.sphere.buffer);

    if !skybox.pipeline.root || !sphere.pipeline.root {
        log_error("cubemap-reflection: could not prepare the draw states");
        return false;
    }

    scene.skybox_state = skybox;
    scene.sphere_state = sphere;
    return true;
}

// One acquire/present for a window frame; the two passes share one submission.
render_frame :: (scene: *Scene, color_view: WGPUTextureView, width, height: s32) -> bool {
    if !color_view || width <= 0 || height <= 0 return false;
    if !update_camera(scene, width, height) return false;

    skybox_target := tgpu.withColorAttachment(scene.skybox_state, .{
        view = color_view,
        clear_value = CLEAR_COLOR,
    });

    sphere_target := tgpu.withColorAttachment(scene.sphere_state, .{
        view = color_view,
        load_op = .Load,
    });

    outcome := tgpu.drawMany(.[
        tgpu.frameDraw(skybox_target, CUBE_VERTEX_COUNT),
        tgpu.frameDraw(sphere_target, cast(u32) scene.sphere_count),
    ]);

    if outcome != .Drawn return false;

    scene.frames += 1;
    return true;
}

update_camera :: (scene: *Scene, width, height: s32) -> bool {
    support.orbit_set_aspect(*scene.camera, cast(float) width / cast(float) height);

    eye := support.orbit_eye(scene.camera);
    next := Camera.{
        view = support.orbit_view(scene.camera),
        projection = scene.camera.projection,
        position = .{ eye.x, eye.y, eye.z, 1 },
    };

    if scene.camera_valid && camera_equal(scene.last_camera, next) return true;

    if !tgpu.write(*scene.root, *scene.camera_uniform, next) return false;

    scene.last_camera = next;
    scene.camera_valid = true;
    scene.camera_writes += 1;
    return true;
}

camera_equal :: (a, b: Camera) -> bool {
    for index: 0..15 {
        if a.view.values[index] != b.view.values[index] return false;
        if a.projection.values[index] != b.projection.values[index] return false;
    }
    return a.position.x == b.position.x && a.position.y == b.position.y &&
           a.position.z == b.position.z && a.position.w == b.position.w;
}

handle_resize :: (scene: *Scene, width, height: s32) -> bool {
    if width <= 0 || height <= 0 return false;
    support.orbit_set_aspect(*scene.camera, cast(float) width / cast(float) height);
    return true;
}

set_subdivisions :: (scene: *Scene, value: s64) -> bool {
    if value < 0 || value > ICOSPHERE_MAX_LEVEL {
        log_error("cubemap-reflection: subdivisions must be 0..%", ICOSPHERE_MAX_LEVEL);
        return false;
    }

    return install_sphere(scene, value, scene.smooth);
}

set_smooth :: (scene: *Scene, smooth: bool) -> bool {
    return install_sphere(scene, scene.subdivisions, smooth);
}

install_sphere :: (scene: *Scene, subdivisions: s64, smooth: bool) -> bool {
    previous := scene.sphere;
    previous_count := scene.sphere_count;
    previous_level := scene.effective_level;
    previous_subdivisions := scene.subdivisions;
    previous_smooth := scene.smooth;
    previous_state := scene.sphere_state;

    vertices, effective, generated := icosphere_generate(*scene.generator, subdivisions, smooth);
    if !generated return false;

    state := tgpu.withVertexBuffer(scene.sphere_state, 0, vertices.buffer);

    if !state.pipeline.root {
        scene.sphere = previous;
        scene.sphere_count = previous_count;
        scene.effective_level = previous_level;
        scene.subdivisions = previous_subdivisions;
        scene.smooth = previous_smooth;
        scene.sphere_state = previous_state;
        return false;
    }

    scene.sphere = vertices;
    scene.sphere_count = vertices.count;
    scene.effective_level = effective;
    scene.subdivisions = subdivisions;
    scene.smooth = smooth;
    scene.sphere_state = state;

    prune_icosphere_cache(*scene.generator, effective, smooth);
    return true;
}

set_environment :: (scene: *Scene, name: string) -> bool {
    if name == scene.cubemap.name return true;

    valid := false;
    for candidate: CUBEMAP_NAMES if candidate == name valid = true;
    if !valid {
        log_error("cubemap-reflection: unknown environment '%'", name);
        return false;
    }

    wgpuDevicePushErrorScope(scene.root.device, .Validation);
    wgpuDevicePushErrorScope(scene.root.device, .OutOfMemory);
    candidate, loaded := load_cubemap(*scene.root, *scene.texture_layout, scene.sampler, name);
    oom_error, oom_message := webgpu_pop_error_scope(scene.instance, scene.root.device);
    validation_error, validation_message := webgpu_pop_error_scope(scene.instance,
                                                                   scene.root.device);

    if !loaded || oom_error != .NoError || validation_error != .NoError {
        log_error("cubemap-reflection: could not load '%': % % / % %", name, oom_error,
                  oom_message, validation_error, validation_message);
        if loaded release_cubemap(*candidate);
        return false;
    }

    if !publish_cubemap(scene, candidate) {
        release_cubemap(*candidate);
        return false;
    }

    return true;
}

// Records the latest live environment request; advance_environment_load begins it next frame.
request_environment :: (scene: *Scene, name: string) -> bool {
    valid := false;
    for candidate: CUBEMAP_NAMES if candidate == name valid = true;

    if !valid {
        log_error("cubemap-reflection: unknown environment '%'", name);
        return false;
    }

    if !scene.has_pending_environment && name == scene.cubemap.name return true;

    scene.requested_environment = name;
    scene.has_environment_request = true;
    return true;
}

cancel_pending_environment :: (scene: *Scene) {
    if !scene.has_pending_environment return;

    cancel_cubemap_load(*scene.pending_environment);
    scene.has_pending_environment = false;
}

// Advances a pending environment by at most one face per call. The active set keeps drawing until
// the candidate is complete, and a superseded candidate is released before its replacement starts.
advance_environment_load :: (scene: *Scene) -> bool {
    if scene.has_environment_request {
        name := scene.requested_environment;
        scene.has_environment_request = false;

        if scene.has_pending_environment && scene.pending_environment.cubemap.name != name {
            cancel_pending_environment(scene);
        }

        if name == scene.cubemap.name {
            cancel_pending_environment(scene);
            return true;
        }

        if !scene.has_pending_environment {
            wgpuDevicePushErrorScope(scene.root.device, .Validation);
            wgpuDevicePushErrorScope(scene.root.device, .OutOfMemory);
            load, began := begin_cubemap_load(*scene.root, *scene.texture_layout, scene.sampler,
                                              name);
            oom_error, oom_message := webgpu_pop_error_scope(scene.instance, scene.root.device);
            validation_error, validation_message := webgpu_pop_error_scope(scene.instance,
                                                                           scene.root.device);

            if !began || oom_error != .NoError || validation_error != .NoError {
                log_error("cubemap-reflection: could not begin '%': % % / % %", name, oom_error,
                          oom_message, validation_error, validation_message);
                if began cancel_cubemap_load(*load);
                return false;
            }

            scene.pending_environment = load;
            scene.has_pending_environment = true;
        }
    }

    if !scene.has_pending_environment return true;

    wgpuDevicePushErrorScope(scene.root.device, .Validation);
    wgpuDevicePushErrorScope(scene.root.device, .OutOfMemory);
    status := step_cubemap_load(*scene.root, *scene.pending_environment);
    oom_error, oom_message := webgpu_pop_error_scope(scene.instance, scene.root.device);
    validation_error, validation_message := webgpu_pop_error_scope(scene.instance,
                                                                   scene.root.device);

    if status == .FAILED || oom_error != .NoError || validation_error != .NoError {
        log_error("cubemap-reflection: environment load failed: % % / % %", oom_error,
                  oom_message, validation_error, validation_message);
        cancel_pending_environment(scene);
        return false;
    }

    if status == .READY {
        candidate := take_cubemap_load(*scene.pending_environment);
        scene.has_pending_environment = false;

        if !publish_cubemap(scene, candidate) {
            release_cubemap(*candidate);
            return false;
        }
    }

    return true;
}

// Publishes a prepared environment to both draw states, then releases the previous one.
publish_cubemap :: (scene: *Scene, candidate: Cubemap) -> bool {
    skybox := tgpu.withBindGroup(scene.skybox_state, 1, candidate.group);
    sphere := tgpu.withBindGroup(scene.sphere_state, 1, candidate.group);

    if !skybox.pipeline.root || !sphere.pipeline.root return false;

    previous := scene.cubemap;
    scene.cubemap = candidate;
    scene.skybox_state = skybox;
    scene.sphere_state = sphere;
    scene.face_uploads += CUBEMAP_LAYER_COUNT;
    release_cubemap(*previous);

    return true;
}

set_material :: (scene: *Scene, material: Material) -> bool {
    if !tgpu.write(*scene.root, *scene.material_uniform, material) return false;

    scene.material = material;
    scene.material_writes += 1;
    return true;
}

// A surface format change builds the new pipeline pair and states first, then swaps them in.
rebuild_for_format :: (scene: *Scene, color_format: WGPUTextureFormat) -> bool {
    wgpuDevicePushErrorScope(scene.root.device, .Validation);
    wgpuDevicePushErrorScope(scene.root.device, .OutOfMemory);

    skybox, skybox_ok := make_skybox_pipeline(scene, color_format);
    sphere: tgpu.Bound_Render_Pipeline;
    sphere_ok := false;
    if skybox_ok sphere, sphere_ok = make_sphere_pipeline(scene, color_format);

    oom_error, oom_message := webgpu_pop_error_scope(scene.instance, scene.root.device);
    validation_error, validation_message := webgpu_pop_error_scope(scene.instance,
                                                                   scene.root.device);

    if !skybox_ok || !sphere_ok || oom_error != .NoError || validation_error != .NoError {
        log_error("cubemap-reflection: format rebuild failed: % % / % %", oom_error, oom_message,
                  validation_error, validation_message);
        if skybox_ok tgpu.release(*skybox);
        if sphere_ok tgpu.release(*sphere);
        return false;
    }

    new_skybox_state := tgpu.withBindGroup(tgpu.Draw_State.{ pipeline = skybox }, 0,
                                           scene.render_group);
    new_skybox_state = tgpu.withBindGroup(new_skybox_state, 1, scene.cubemap.group);
    new_skybox_state = tgpu.withVertexBuffer(new_skybox_state, 0, scene.cube_buffer);

    new_sphere_state := tgpu.withBindGroup(tgpu.Draw_State.{ pipeline = sphere }, 0,
                                           scene.render_group);
    new_sphere_state = tgpu.withBindGroup(new_sphere_state, 1, scene.cubemap.group);
    new_sphere_state = tgpu.withVertexBuffer(new_sphere_state, 0, scene.sphere.buffer);

    if !new_skybox_state.pipeline.root || !new_sphere_state.pipeline.root {
        tgpu.release(*skybox);
        tgpu.release(*sphere);
        return false;
    }

    tgpu.release(*scene.skybox_pipeline);
    tgpu.release(*scene.sphere_pipeline);

    scene.skybox_pipeline = skybox;
    scene.sphere_pipeline = sphere;
    scene.skybox_state = new_skybox_state;
    scene.sphere_state = new_sphere_state;

    if scene.has_canvas tgpu.contextRebuildComplete(*scene.canvas);
    return true;
}

deinit :: (scene: *Scene) {
    cancel_pending_environment(scene);
    destroy_icosphere_generator(*scene.generator);

    if scene.has_canvas {
        tgpu.release(*scene.canvas);
        scene.has_canvas = false;
    }

    tgpu.destroy(*scene.root);
    scene.* = .{};
}

SKYBOX_VERTEX_WGSL :: #string WGSL
struct CubeInput {
    @location(0) position: vec3f,
    @location(1) uv: vec2f,
};

struct SkyboxOut {
    @builtin(position) pos: vec4f,
    @location(0) tex_coord: vec3f,
};

@vertex
fn sky_vs(in: CubeInput) -> SkyboxOut {
    let view_position = camera.view * vec4f(in.position, 0.0);
    var out: SkyboxOut;
    out.pos = camera.projection * vec4f(view_position.xyz, 1.0);
    out.tex_coord = in.position;
    return out;
}
WGSL

SKYBOX_FRAGMENT_WGSL :: #string WGSL
struct SkyboxOut {
    @builtin(position) pos: vec4f,
    @location(0) tex_coord: vec3f,
};

@fragment
fn sky_fs(in: SkyboxOut) -> @location(0) vec4f {
    return textureSample(cubemap, texSampler, normalize(in.tex_coord));
}
WGSL

SPHERE_VERTEX_WGSL :: #string WGSL
struct SphereInput {
    @location(0) position: vec4f,
    @location(1) normal: vec4f,
};

struct SphereOut {
    @builtin(position) pos: vec4f,
    @location(0) normal: vec4f,
    @location(1) world_pos: vec4f,
};

@vertex
fn sphere_vs(in: SphereInput) -> SphereOut {
    var out: SphereOut;
    out.pos = camera.projection * (camera.view * in.position);
    out.normal = in.normal;
    out.world_pos = in.position;
    return out;
}
WGSL

SPHERE_FRAGMENT_WGSL :: #string WGSL
struct SphereOut {
    @builtin(position) pos: vec4f,
    @location(0) normal: vec4f,
    @location(1) world_pos: vec4f,
};

@fragment
fn sphere_fs(in: SphereOut) -> @location(0) vec4f {
    let normal = normalize(in.normal.xyz);
    let light_direction = normalize(light.direction);

    let ambient_light = material.ambient * light.color * light.intensity;

    let diffuse_factor = max(dot(normal, light_direction), 0.0);
    let diffuse_light = material.diffuse * light.color * light.intensity * diffuse_factor;

    let view_direction = normalize(camera.position.xyz - in.world_pos.xyz);
    let reflection_direction = reflect(-light_direction, normal);
    let specular_factor = pow(max(dot(view_direction, reflection_direction), 0.0),
                              material.shininess);
    let specular_light = material.specular * light.color * light.intensity * specular_factor;

    let reflection_vector = reflect(-view_direction, normal);
    let environment_color = textureSample(cubemap, texSampler, reflection_vector);

    let direct_lighting = ambient_light + (diffuse_light + specular_light);
    let final_color = mix(direct_lighting, environment_color.rgb, material.reflectivity);

    return vec4f(final_color, 1.0);
}
WGSL
