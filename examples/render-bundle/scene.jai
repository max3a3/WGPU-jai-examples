// Scene setup matching index.ts: root and canvas, cube geometry, uniforms, groups, pipeline, depth,
// cube storage and the bundle, plus generate_cubes/record_draws/build_bundle/set_cube_count and the
// shared colour+depth frame recorder over the window and offscreen paths.

#import "Basic";
#import "Math";
#import "Extensions/WebGPU";
support :: #import "Example_Support";

#load "schemas.jai";
#load "geometry.jai";
#load "shaders.jai";
#load "input.jai";

WARMUP_FRAMES :: 5;
CUBE_COUNTS: [9] s64 = .[1024, 4096, 8192, 16384, 32768, 65536, 131_072, 262_144, 524_288];
DEFAULT_CUBE_COUNT :: 1024;
TERRAIN_SIZE :: 50.0;
TERRAIN_HEIGHT :: 6.0;
NOISE_SCALE :: 0.3;
DEPTH_FORMAT :: WGPUTextureFormat.Depth24Plus;
CLEAR_COLOR :: WGPUColor.{ r = 1.0, g = 0.85, b = 0.74, a = 1.0 };

Scene :: struct {
    root: tgpu.Root;
    canvas: tgpu.Canvas_Context;
    has_canvas: bool;
    direct: bool;

    camera: support.Orbit_Camera;
    vertex_buffer: tgpu.Buffer;
    camera_uniform: tgpu.Typed_Uniform(Camera);
    terrain_uniform: tgpu.Typed_Uniform(Terrain_Params);

    camera_layout: tgpu.Shared_Bind_Group_Layout;
    cube_layout: tgpu.Shared_Bind_Group_Layout;
    terrain_layout: tgpu.Shared_Bind_Group_Layout;
    camera_group: tgpu.BindGroup;
    cube_group: tgpu.BindGroup;
    terrain_group: tgpu.BindGroup;

    pipeline: tgpu.Bound_Render_Pipeline;
    cubes: tgpu.Mutable(Cube);
    cube_count: s64;
    draw_state: tgpu.Draw_State;

    bundle: tgpu.Render_Bundle;
    has_bundle: bool;
    bundle_builds: u64;
    bundle_build_ms: float;

    depth: tgpu.Texture;
    frame_width, frame_height: s32;
    // Cached camera write and per-frame recorder counters.
    last_camera: Camera;
    camera_uploaded: bool;
    camera_uploads: u64;
    frames_drawn: u64;
    timed_frames: u64;
    record_ns: s64;
    submit_ns: s64;
    last_record_draws: u64;
    execute_calls: u64;
}

cube_count_allowed :: (count: s64) -> bool {
    for allowed: CUBE_COUNTS if allowed == count return true;
    return false;
}

// A root over the borrowed device. `init_resources` needs a canvas format, so a windowed run
// configures the canvas between the two.
init_scene :: (scene: *Scene, device: WGPUDevice) -> bool {
    scene.* = .{};

    root, root_ok := tgpu.initFromDevice(device);
    if !root_ok return false;
    scene.root = root;

    return true;
}

init_resources :: (scene: *Scene, cube_count: s64, direct: bool, color_format: WGPUTextureFormat) -> bool {
    scene.direct = direct;
    scene.camera = support.orbit_start(xyz(0, 10, 30), xyz(0, 0, 0), 1,
                                       .{ min_radius = 5, max_radius = 100 });

    vertices := create_cube_geometry();
    defer array_free(vertices);

    buffer_ok: bool;
    scene.vertex_buffer, buffer_ok = tgpu.createVertexBuffer(*scene.root, vertices);
    if !buffer_ok return false;

    initial_camera := Camera.{
        position = .{ 0, 10, 30, 1 },
        viewProjection = wm.IDENTITY,
    };
    scene.camera_uniform, buffer_ok = tgpu.createUniform(*scene.root, Camera, initial_camera,
                                                         camera_record());
    if !buffer_ok return false;

    scene.terrain_uniform, buffer_ok = tgpu.createUniform(*scene.root, Terrain_Params, .{
        terrainHeight = TERRAIN_HEIGHT,
        noiseScale = NOISE_SCALE,
    }, terrain_record());
    if !buffer_ok return false;

    camera_ok: bool;
    scene.camera_layout, camera_ok = tgpu.bindGroupLayout(*scene.root,
                                                          .[camera_binding(camera_record())]);
    if !camera_ok return false;

    scene.cube_layout, camera_ok = tgpu.bindGroupLayout(*scene.root, .[cube_binding(1)]);
    if !camera_ok return false;

    scene.terrain_layout, camera_ok = tgpu.bindGroupLayout(*scene.root,
                                                           .[terrain_binding(terrain_record())]);
    if !camera_ok return false;

    scene.camera_group, camera_ok = tgpu.createBindGroup(*scene.root, scene.camera_layout,
                                                         .[tgpu.namedEntry("camera", scene.camera_uniform)]);
    if !camera_ok return false;

    scene.terrain_group, camera_ok = tgpu.createBindGroup(*scene.root, scene.terrain_layout,
                                                          .[tgpu.namedEntry("terrain", scene.terrain_uniform)]);
    if !camera_ok return false;

    if !create_pipeline(scene, color_format) return false;

    return set_cube_count(scene, cube_count);
}

create_pipeline :: (scene: *Scene, color_format: WGPUTextureFormat) -> bool {
    pipeline, pipeline_ok := make_pipeline(scene, color_format);
    if pipeline_ok scene.pipeline = pipeline;
    return pipeline_ok;
}

// Builds a pipeline for `color_format` without touching the scene, so a failed rebuild leaves the
// current pipeline and bundle usable.
make_pipeline :: (scene: *Scene, color_format: WGPUTextureFormat) -> pipeline: tgpu.Bound_Render_Pipeline, success: bool {
    vertex_source := compose_vertex_source(scene);
    defer free(vertex_source);
    fragment_source := compose_fragment_source(scene);
    defer free(fragment_source);

    layouts: [3] WGPUBindGroupLayout = .[
        scene.camera_layout.native_layout,
        scene.cube_layout.native_layout,
        scene.terrain_layout.native_layout,
    ];

    return tgpu.createRenderPipeline(*scene.root, .{
        vertex_buffer = scene.vertex_buffer,
        vertex = tgpu.vertexFn(vertex_source, "vs"),
        fragment = tgpu.fragmentFn(fragment_source, "fs"),
        targets = .{ format = color_format },
        bind_group_layouts = layouts,
        depth_stencil = .{ format = DEPTH_FORMAT, depth_write_enabled = true, compare = .Less },
    });
}

compose_vertex_source :: (scene: *Scene) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    declarations: [3] string = .[
        tgpu.sharedLayoutWGSL(*scene.camera_layout, 0, .Vertex),
        tgpu.sharedLayoutWGSL(*scene.cube_layout, 1, .Vertex),
        tgpu.sharedLayoutWGSL(*scene.terrain_layout, 2, .Vertex),
    ];
    for source: declarations {
        append(*builder, source);
        append(*builder, "\n");
        free(source);
    }

    append(*builder, NOISE_WGSL);
    append(*builder, "
");
    append(*builder, CUBE_VERTEX_WGSL);
    return builder_to_string(*builder);
}

compose_fragment_source :: (scene: *Scene) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    declarations := tgpu.sharedLayoutWGSL(*scene.camera_layout, 0, .Fragment);
    append(*builder, declarations);
    append(*builder, "\n");
    free(declarations);
    append(*builder, CUBE_FRAGMENT_WGSL);

    return builder_to_string(*builder);
}

// The reference's per-cube model matrices: a `ceil(sqrt(count))` square grid with half-cell offsets
// and a uniform scale, uploaded as one contiguous storage range.
generate_cubes :: (count: s64) -> models: [..]Cube {
    array_reserve(*models, count);
    grid_res := cast(s64) ceil(sqrt(cast(float) count));
    cube_scale := TERRAIN_SIZE / cast(float) grid_res;
    half := TERRAIN_SIZE * 0.5;

    for i: 0..count - 1 {
        gx := i % grid_res;
        gz := i / grid_res;
        x := cast(float) gx * cube_scale - half + cube_scale * 0.5;
        z := cast(float) gz * cube_scale - half + cube_scale * 0.5;

        model := wm.scale(wm.translation(.{ x, 0, z }), .{ cube_scale, cube_scale, cube_scale });
        array_add(*models, Cube.{ model = model });
    }

    return models;
}

// Records the same command sequence into a render pass or a bundle encoder. One draw per cube, with
// firstInstance selecting the cube's storage model.
record_draws :: (recorder: *tgpu.Render_Recorder, state: tgpu.Draw_State, count: u32) -> bool {
    if !tgpu.recorderBindState(recorder, state) return false;

    return tgpu.recorderDrawRange(recorder, VERTS_PER_CUBE, count, 1, 0, 0);
}

build_bundle :: (scene: *Scene, pipeline: tgpu.Bound_Render_Pipeline, state: tgpu.Draw_State,
                 count: s64) -> bundle: tgpu.Render_Bundle, success: bool {
    recorder, recorder_ok := tgpu.beginRenderBundle(*scene.root, pipeline.color_format,
                                                    DEPTH_FORMAT, 1, "cube-grid");
    if !recorder_ok return .{}, false;

    if !record_draws(*recorder, state, cast(u32) count) {
        tgpu.releaseRenderRecorder(*recorder);
        return .{}, false;
    }

    return tgpu.finishRenderBundle(*recorder);
}

// Replaces the cube storage, group, prepared state and bundle. The new set is built first; a
// failure leaves the previous scene untouched. The old bundle is released before its group and
// storage because the recording references both.
set_cube_count :: (scene: *Scene, count: s64) -> bool {
    if !scene.root.device {
        log_error("render-bundle: set_cube_count needs a live root");
        return false;
    }

    if !cube_count_allowed(count) {
        log_error("render-bundle: % cubes is not one of the allowed counts", count);
        return false;
    }

    if scene.cubes.buffer.root && scene.cube_count == count return true;

    new_cubes, cubes_ok := tgpu.createMutable(*scene.root, Cube, count);
    if !cubes_ok return false;

    models := generate_cubes(count);
    defer array_free(models);

    if !tgpu.write(*scene.root, new_cubes, models) {
        tgpu.release(*new_cubes.buffer);
        return false;
    }

    new_group, group_ok := tgpu.createBindGroup(*scene.root, scene.cube_layout,
                                                .[tgpu.namedStorageEntry("cubes", new_cubes)]);
    if !group_ok {
        tgpu.release(*new_cubes.buffer);
        return false;
    }

    new_state := build_draw_state(scene, scene.pipeline, new_group);
    if !new_state.pipeline.root {
        tgpu.release(*new_group);
        tgpu.release(*new_cubes.buffer);
        return false;
    }

    new_bundle: tgpu.Render_Bundle;
    bundle_ok := true;
    start_ns := to_nanoseconds(current_time_monotonic());
    if !scene.direct {
        new_bundle, bundle_ok = build_bundle(scene, scene.pipeline, new_state, count);
        if !bundle_ok {
            tgpu.release(*new_group);
            tgpu.release(*new_cubes.buffer);
            return false;
        }
    }
    elapsed_ns := to_nanoseconds(current_time_monotonic()) - start_ns;

    if scene.has_bundle {
        tgpu.release(*scene.bundle);
        scene.has_bundle = false;
    }
    if scene.cube_group.root tgpu.release(*scene.cube_group);
    if scene.cubes.buffer.root tgpu.release(*scene.cubes.buffer);

    scene.cubes = new_cubes;
    scene.cube_group = new_group;
    scene.cube_count = count;
    scene.draw_state = new_state;

    if !scene.direct {
        scene.bundle = new_bundle;
        scene.has_bundle = true;
        scene.bundle_builds += 1;
        scene.bundle_build_ms = cast(float) elapsed_ns / 1_000_000.0;
    }

    return true;
}

build_draw_state :: (scene: *Scene, pipeline: tgpu.Bound_Render_Pipeline,
                     cube_group: tgpu.BindGroup) -> tgpu.Draw_State {
    state := tgpu.withBindGroup(tgpu.Draw_State.{ pipeline = pipeline }, 0, scene.camera_group);
    state = tgpu.withBindGroup(state, 1, cube_group);
    state = tgpu.withBindGroup(state, 2, scene.terrain_group);

    return tgpu.withVertexBuffer(state, 0, scene.vertex_buffer);
}

update_camera :: (scene: *Scene, width, height: s32) -> bool {
    if width <= 0 || height <= 0 return false;

    support.orbit_set_aspect(*scene.camera, cast(float) width / cast(float) height);
    eye := support.orbit_eye(scene.camera);
    view_projection := wm.multiply(scene.camera.projection, support.orbit_view(scene.camera));

    next := Camera.{
        position = .{ eye.x, eye.y, eye.z, 1 },
        viewProjection = view_projection,
    };

    if scene.camera_uploaded && camera_equal(scene.last_camera, next) return true;

    if !tgpu.write(*scene.root, *scene.camera_uniform, next) return false;

    scene.last_camera = next;
    scene.camera_uploaded = true;
    scene.camera_uploads += 1;

    return true;
}

camera_equal :: (a, b: Camera) -> bool {
    if a.position.x != b.position.x || a.position.y != b.position.y ||
       a.position.z != b.position.z || a.position.w != b.position.w return false;

    for index: 0..15 {
        if a.viewProjection.values[index] != b.viewProjection.values[index] return false;
    }

    return true;
}

// A new extent replaces the depth attachment only after the new texture exists, so a failed
// creation leaves the previous one usable.
ensure_depth :: (scene: *Scene, width, height: s32) -> bool {
    if scene.depth.root && scene.depth.width == width && scene.depth.height == height return true;

    next, depth_ok := tgpu.createTexture(*scene.root, .{
        width = width, height = height, format = DEPTH_FORMAT, usage = .RenderAttachment,
        label = "render-bundle depth",
    });

    if !depth_ok return false;

    if scene.depth.root tgpu.release(*scene.depth);

    scene.depth = next;

    return true;
}

// One colour+depth pass: clear, replay the bundle (or record every draw), submit once.
draw_scene :: (scene: *Scene, color_view: WGPUTextureView, width, height: s32) -> bool {
    if !color_view || width <= 0 || height <= 0 return false;
    if !update_camera(scene, width, height) return false;
    if !ensure_depth(scene, width, height) return false;

    color: WGPURenderPassColorAttachment;
    color.view = color_view;
    color.loadOp = .Clear;
    color.storeOp = .Store;
    color.clearValue = CLEAR_COLOR;

    depth: WGPURenderPassDepthStencilAttachment;
    depth.view = scene.depth.native_view;
    depth.depthLoadOp = .Clear;
    depth.depthStoreOp = .Store;
    depth.depthClearValue = 1.0;

    desc: WGPURenderPassDescriptor;
    desc.colorAttachmentCount = 1;
    desc.colorAttachments = *color;
    desc.depthStencilAttachment = *depth;

    record_start := to_nanoseconds(current_time_monotonic());
    encoder := wgpuDeviceCreateCommandEncoder(scene.root.device, null);
    if !encoder return false;
    defer wgpuCommandEncoderRelease(encoder);

    pass := wgpuCommandEncoderBeginRenderPass(encoder, *desc);
    if !pass {
        log_error("render-bundle: could not begin the render pass");
        return false;
    }

    recorded := false;

    if scene.direct {
        recorder := tgpu.recorderForPass(pass);
        recorded = record_draws(*recorder, scene.draw_state, cast(u32) scene.cube_count);
        scene.last_record_draws = recorder.draw_count;
    } else if scene.has_bundle {
        recorded = tgpu.executeRenderBundle(pass, *scene.bundle, scene.pipeline.color_format,
                                            DEPTH_FORMAT, 1);
        if recorded scene.execute_calls += 1;
    }

    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    if !recorded return false;

    commands := wgpuCommandEncoderFinish(encoder, null);
    if !commands return false;
    defer wgpuCommandBufferRelease(commands);

    record_end := to_nanoseconds(current_time_monotonic());
    submit_start := record_end;
    wgpuQueueSubmit(scene.root.queue, 1, *commands);

    if scene.frames_drawn >= WARMUP_FRAMES {
        scene.record_ns += record_end - record_start;
        scene.submit_ns += to_nanoseconds(current_time_monotonic()) - submit_start;
        scene.timed_frames += 1;
    }

    scene.frames_drawn += 1;
    return true;
}

canvas_submit :: (view: WGPUTextureView, userdata: *void) -> bool {
    scene := cast(*Scene) userdata;
    return draw_scene(scene, view, scene.frame_width, scene.frame_height);
}

// A surface format change invalidates the pipeline and bundle but not the layouts, groups or
// storage. Rebuild the pass-signature resources against the new format.
// Builds the new pipeline, state and bundle first; a failure leaves the current set untouched.
rebuild_for_format :: (scene: *Scene, color_format: WGPUTextureFormat) -> bool {
    pipeline, pipeline_ok := make_pipeline(scene, color_format);
    if !pipeline_ok return false;

    state := build_draw_state(scene, pipeline, scene.cube_group);

    if !state.pipeline.root {
        tgpu.release(*pipeline);
        return false;
    }

    new_bundle: tgpu.Render_Bundle;
    if !scene.direct {
        bundle_ok: bool;
        new_bundle, bundle_ok = build_bundle(scene, pipeline, state, scene.cube_count);
        if !bundle_ok {
            tgpu.release(*pipeline);
            return false;
        }
    }

    if scene.has_bundle {
        tgpu.release(*scene.bundle);
        scene.has_bundle = false;
    }
    tgpu.release(*scene.pipeline);

    scene.pipeline = pipeline;
    scene.draw_state = state;

    if !scene.direct {
        scene.bundle = new_bundle;
        scene.has_bundle = true;
        scene.bundle_builds += 1;
    }

    if scene.has_canvas tgpu.contextRebuildComplete(*scene.canvas);
    return true;
}

deinit_scene :: (scene: *Scene) {
    if scene.has_canvas {
        tgpu.release(*scene.canvas);
        scene.has_canvas = false;
    }

    tgpu.destroy(*scene.root);
    scene.* = .{};
}
