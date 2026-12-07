// Shared scene for the windowed and offscreen point-light entry points.
//
// Section order follows `ts-reference/point-light.ts`: records, scene resources, bind groups,
// shaders, pipelines and frame data. Six depth-only passes write one cube face each; the colour
// passes sample that cube with a comparison sampler and resolve 4x MSAA.
#import "Basic";
#import "Math";
#import "Extensions/WebGPU";
#import "WGPU_Matrix";
#load "geometry.jai";
#load "camera.jai";
#load "shaders.jai";

POINT_LIGHT_CLEAR :: WGPUColor.{ 0, 0, 0, 1 };

POINT_LIGHT_SHADOW_FORMAT :: WGPUTextureFormat.Depth24Plus;

POINT_LIGHT_SAMPLE_COUNT :: 4;

POINT_LIGHT_WINDOW_SHADOW_SIZE :: 1024;

// Data Structures

// `position` occupies the first vec3f. The 16-byte alignment rounds the host record to the uniform
// struct's 16-byte size.
Point_Light_Light :: struct {
    position: [3] float32 #align 16;
}

point_light_light_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("LightPosition", 16, .[
        tgpu.uniformVec3f("position", 0),
    ]);
}

// Three shadow scalars and the padding the uniform address space requires.
Point_Light_Shadow_Params :: struct {
    disk_radius: float32;
    normal_bias_base: float32;
    normal_bias_slope: float32;
    padding: float32;
}

point_light_shadow_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("ShadowParams", 16, .[
        tgpu.uniformF32("disk_radius", 0),
        tgpu.uniformF32("normal_bias_base", 4),
        tgpu.uniformF32("normal_bias_slope", 8),
        tgpu.uniformF32("padding", 12),
    ]);
}

// The 32 fixed PCF offsets as one uniform array of vec4f.
Point_Light_Samples :: struct {
    items: [POINT_LIGHT_PCF_SAMPLES][4] float32;
}

point_light_samples_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("PcfSamples", POINT_LIGHT_PCF_SAMPLES * 16, .[
        tgpu.uniformVec4fArray("items", 0, POINT_LIGHT_PCF_SAMPLES),
    ]);
}

Point_Light_Scene :: struct {
    format: WGPUTextureFormat;
    shadow_size: s32;
    shadow_far: float;
    pcf_samples: s64;
    camera: tgpu.Typed_Uniform(Point_Light_Camera_Data);
    camera_control: Point_Light_Camera;
    light: tgpu.Typed_Uniform(Point_Light_Light);
    shadow_params: tgpu.Typed_Uniform(Point_Light_Shadow_Params);
    samples: tgpu.Typed_Uniform(Point_Light_Samples);
    mesh: tgpu.Buffer;
    index_buffer: tgpu.Buffer;
    instance_buffer: tgpu.Buffer;
    boxes: [POINT_LIGHT_INSTANCE_COUNT] Point_Light_Box;
    instances: [POINT_LIGHT_INSTANCE_COUNT] Point_Light_Instance;
    shadow_texture: tgpu.Texture;
    shadow_face_views: [6] tgpu.Texture_View;
    shadow_cube_view: tgpu.Texture_View;
    shadow_sampler: tgpu.Sampler;
    camera_light_layout: tgpu.Shared_Bind_Group_Layout;
    scene_layout: tgpu.Shared_Bind_Group_Layout;
    face_cameras: [6] tgpu.Typed_Uniform(Point_Light_Camera_Data);
    face_groups: [6] tgpu.BindGroup;
    scene_group: tgpu.BindGroup;
    indicator_group: tgpu.BindGroup;
    shadow_pipeline: tgpu.Bound_Render_Pipeline;
    scene_pipeline: tgpu.Bound_Render_Pipeline;
    marker_pipeline: tgpu.Bound_Render_Pipeline;
    shadow_states: [6] tgpu.Draw_State;
    scene_state: tgpu.Draw_State;
    marker_state: tgpu.Draw_State;
}

point_light_initial_shadow_params :: () -> Point_Light_Shadow_Params {
    params: Point_Light_Shadow_Params;
    params.disk_radius = POINT_LIGHT_DISK_RADIUS;
    params.normal_bias_base = POINT_LIGHT_NORMAL_BIAS_BASE;
    params.normal_bias_slope = POINT_LIGHT_NORMAL_BIAS_SLOPE;

    return params;
}

// Scene Resources

// Creates the geometry, the six-layer shadow cube, the comparison sampler, the uniforms, both
// shared layouts and the seven groups. Pipelines and per-size targets are created afterwards.
//
// `shadow_far` and `pcf_samples` are the scene's inputs: they drive the face projection, the CPU
// sample disk and the stages' overrides. The sample uniform is sized for the bound
// `POINT_LIGHT_PCF_SAMPLES`; a smaller count fills only the first entries.
create_point_light_scene :: (root: *tgpu.Root, format: WGPUTextureFormat, shadow_size: s32,
                             shadow_far: float, pcf_samples: s64) -> scene: Point_Light_Scene, success: bool {
    if !root || root.closed {
        log_error("point light: create_point_light_scene needs a live root");
        return .{}, false;
    }

    if shadow_size <= 0 {
        log_error("point light: the shadow size must be positive, got %", shadow_size);
        return .{}, false;
    }

    if shadow_far <= 0 {
        log_error("point light: the shadow far plane must be positive, got %", shadow_far);
        return .{}, false;
    }

    if pcf_samples <= 0 || pcf_samples > POINT_LIGHT_PCF_SAMPLES {
        log_error("point light: % PCF samples do not fit the % entry sample array", pcf_samples,
                  POINT_LIGHT_PCF_SAMPLES);
        return .{}, false;
    }

    scene.format = format;
    scene.shadow_size = shadow_size;
    scene.shadow_far = shadow_far;
    scene.pcf_samples = pcf_samples;
    scene.camera_control = point_light_camera_start(POINT_LIGHT_INITIAL_EYE, xyz(0, 0, 0), 1);
    scene.boxes = point_light_initial_boxes();
    point_light_fill_instances(*scene.boxes, *scene.instances);

    geometry := point_light_box_geometry();

    scene.mesh, success = tgpu.createVertexBuffer(root, geometry.vertices);
    if !success return .{}, false;

    scene.index_buffer, success = tgpu.createIndexBuffer(root, geometry.indices);
    if !success return .{}, false;

    scene.instance_buffer, success = tgpu.createVertexBuffer(root, scene.instances);
    if !success return .{}, false;

    scene.shadow_texture, success = tgpu.createTexture(root, .{
        width = shadow_size,
        height = shadow_size,
        format = POINT_LIGHT_SHADOW_FORMAT,
        usage = .RenderAttachment | .TextureBinding,
        layers = 6,
        label = "point light shadow cube",
    });
    if !success return .{}, false;

    for index: 0..5 {
        scene.shadow_face_views[index], success = tgpu.createDepthFaceView(root, scene.shadow_texture,
                                                                          cast(u32) index);
        if !success return .{}, false;
    }

    scene.shadow_cube_view, success = tgpu.createDepthCubeView(root, scene.shadow_texture);
    if !success return .{}, false;

    scene.shadow_sampler, success = tgpu.createComparisonSampler(root);
    if !success return .{}, false;

    scene.camera, success = tgpu.createUniform(root, Point_Light_Camera_Data,
                                               point_light_camera_data(scene.camera_control),
                                               point_light_camera_record());
    if !success return .{}, false;

    light_value: Point_Light_Light;
    light_position := point_light_position();
    light_value.position = float32.[light_position.x, light_position.y, light_position.z];

    scene.light, success = tgpu.createUniform(root, Point_Light_Light, light_value,
                                              point_light_light_record());
    if !success return .{}, false;

    scene.shadow_params, success = tgpu.createUniform(root, Point_Light_Shadow_Params,
                                                      point_light_initial_shadow_params(),
                                                      point_light_shadow_record());
    if !success return .{}, false;

    samples_value: Point_Light_Samples;
    samples_value.items = point_light_pcf_samples(scene.pcf_samples);

    scene.samples, success = tgpu.createUniform(root, Point_Light_Samples, samples_value,
                                                point_light_samples_record());
    if !success return .{}, false;

    // Six distinct camera buffers, so queued writes cannot make every face share one matrix.
    matrices := point_light_shadow_matrices(light_position, scene.shadow_far);

    for index: 0..5 {
        data: Point_Light_Camera_Data;
        data.view_projection = matrices[index];

        scene.face_cameras[index], success = tgpu.createUniform(root, Point_Light_Camera_Data, data,
                                                                point_light_camera_record());
        if !success return .{}, false;
    }

    return create_point_light_groups(root, *scene);
}

#scope_file

// Builds the two shared layouts and the seven groups they create.
create_point_light_groups :: (root: *tgpu.Root, base: Point_Light_Scene) -> scene: Point_Light_Scene, success: bool {
    scene = base;

    camera_light_bindings: [2] tgpu.Uniform_Binding = .[
        tgpu.uniformBinding("camera", Point_Light_Camera_Data, point_light_camera_record(), .Vertex),
        // The marker vertex stage places its cube relative to the light.
        tgpu.uniformBinding("light", Point_Light_Light, point_light_light_record(), .Vertex | .Fragment),
    ];

    scene.camera_light_layout, success = tgpu.bindGroupLayout(root, camera_light_bindings);
    if !success return .{}, false;

    scene_bindings: [6] tgpu.Uniform_Binding = .[
        tgpu.uniformBinding("camera", Point_Light_Camera_Data, point_light_camera_record(), .Vertex),
        tgpu.depthCubeBinding("shadow_depth_cube", .Fragment),
        tgpu.comparisonSamplerBinding("shadow_sampler", .Fragment),
        tgpu.uniformBinding("light", Point_Light_Light, point_light_light_record(), .Fragment),
        tgpu.uniformBinding("shadow_params", Point_Light_Shadow_Params, point_light_shadow_record(), .Fragment),
        tgpu.uniformBinding("samples", Point_Light_Samples, point_light_samples_record(), .Fragment),
    ];

    scene.scene_layout, success = tgpu.bindGroupLayout(root, scene_bindings);
    if !success return .{}, false;

    for index: 0..5 {
        entries: [2] tgpu.Named_Entry = .[
            tgpu.namedEntry("camera", scene.face_cameras[index]),
            tgpu.namedEntry("light", scene.light),
        ];

        scene.face_groups[index], success = tgpu.createBindGroup(root, scene.camera_light_layout, entries);
        if !success return .{}, false;
    }

    scene_entries: [6] tgpu.Named_Entry = .[
        tgpu.namedEntry("camera", scene.camera),
        tgpu.namedDepthCubeEntry("shadow_depth_cube", scene.shadow_cube_view),
        tgpu.namedSamplerEntry("shadow_sampler", scene.shadow_sampler),
        tgpu.namedEntry("light", scene.light),
        tgpu.namedEntry("shadow_params", scene.shadow_params),
        tgpu.namedEntry("samples", scene.samples),
    ];

    scene.scene_group, success = tgpu.createBindGroup(root, scene.scene_layout, scene_entries);
    if !success return .{}, false;

    indicator_entries: [2] tgpu.Named_Entry = .[
        tgpu.namedEntry("camera", scene.camera),
        tgpu.namedEntry("light", scene.light),
    ];

    scene.indicator_group, success = tgpu.createBindGroup(root, scene.camera_light_layout,
                                                          indicator_entries);
    if !success return .{}, false;

    return scene, true;
}
