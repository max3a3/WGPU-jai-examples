#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "Math";
String :: #import "String";
#import "Extensions/WebGPU";
#load "scene.jai";

checks, failures: s64;

INDEXED_INSTANCE :: 528;

Noise_Probe :: struct {
    value: float;
}

Probe_Resources :: struct {
    results: tgpu.Mutable(Noise_Probe);
}

NOISE_PROBE_SOURCE :: #run String.join(NOISE_WGSL, "
", NOISE_PROBE_WGSL);

NOISE_PROBE_WGSL :: #string WGSL
const probe_coords = array<vec2f, 8>(
    vec2f(0.0, 0.0),
    vec2f(0.5, 0.5),
    vec2f(-1.25, 2.75),
    vec2f(3.1, -0.4),
    vec2f(-4.2, -3.7),
    vec2f(7.25, 0.125),
    vec2f(-0.001, 0.999),
    vec2f(12.5, -8.25),
);

fn update(index: u32) {
    results[index].value = fbm(probe_coords[index]);
}
WGSL

main :: () {
    ok := run_smoke();
    report := make_leak_report();
    count, bytes: s64;
    for summary: report.sorted_summaries {
        count += summary.count;
        bytes += summary.bytes;
    }
    if count != 0 log_leak_report(report);
    print("render bundle smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);
    if !ok || count != 0 exit(1);
}

run_smoke :: () -> bool {
    instance := wgpuCreateInstance(null);
    if !instance return false;
    defer wgpuInstanceRelease(instance);
    adapter := webgpu_request_adapter(instance);
    if !adapter return false;
    defer wgpuAdapterRelease(adapter);
    device := support.request_device(instance, adapter);
    if !device return false;
    defer wgpuDeviceRelease(device);
    queue := wgpuDeviceGetQueue(device);
    defer wgpuQueueRelease(queue);

    wgpuDevicePushErrorScope(device, .Validation);
    ok := run_checks(instance, device, queue);
    error_type, message := webgpu_pop_error_scope(instance, device);
    check(error_type == .NoError, "WebGPU validation: %: %", error_type, message);
    print("render bundle smoke: % checks, % failed\n", checks, failures);
    return ok && failures == 0;
}

run_checks :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    check_geometry();
    check_layouts();
    check_grids();
    check_input_gesture();
    if !check_noise(instance, device, queue) return false;

    scene: Scene;
    defer deinit_scene(*scene);
    if !check(init_scene(*scene, device), "scene root failed") return false;
    if !check(init_resources(*scene, DEFAULT_CUBE_COUNT, false, .RGBA8Unorm),
              "scene init failed") return false;

    check(scene.bundle_builds == 1 && scene.bundle.draw_count == DEFAULT_CUBE_COUNT,
          "initial bundle differs");
    check(scene.pipeline.color_format == .RGBA8Unorm && scene.pipeline.depth_format == DEPTH_FORMAT,
          "pipeline formats differ");

    bundle_target, target_ok := create_target(*scene.root, 192, 192, .RGBA8Unorm);
    defer tgpu.release(*bundle_target);
    if !check(target_ok, "bundle target failed") return false;

    executes := scene.execute_calls;
    check(draw_scene(*scene, bundle_target.native_view, 192, 192), "bundle frame failed");
    check(scene.execute_calls == executes + 1, "the bundle frame did not replay once");
    check(scene.camera_uploads == 1, "the first frame did not upload the camera");
    bundle_pixels := read_texture(instance, device, queue, bundle_target, 192, 192);
    defer array_free(bundle_pixels);

    // Resampling the same pose and extent writes neither the camera nor a new bundle.
    uploads := scene.camera_uploads;
    records := scene.bundle.record;
    check(draw_scene(*scene, bundle_target.native_view, 192, 192), "repeat bundle frame failed");
    check(scene.camera_uploads == uploads && scene.bundle.record == records,
          "an unchanged camera or pose was uploaded");

    // The direct path records the same arguments every frame.
    scene.direct = true;
    direct_target, direct_ok := create_target(*scene.root, 192, 192, .RGBA8Unorm);
    defer tgpu.release(*direct_target);
    if !check(direct_ok, "direct target failed") return false;
    executes = scene.execute_calls;
    check(draw_scene(*scene, direct_target.native_view, 192, 192), "direct frame failed");
    check(scene.last_record_draws == cast(u64) DEFAULT_CUBE_COUNT,
          "the direct frame recorded % draws", scene.last_record_draws);
    check(scene.execute_calls == executes, "a direct frame replayed a bundle");
    direct_pixels := read_texture(instance, device, queue, direct_target, 192, 192);
    defer array_free(direct_pixels);
    scene.direct = false;

    check(different_pixels(bundle_pixels, direct_pixels) == 0,
          "bundle and direct frames differ");
    check(non_background_pixels(bundle_pixels) > 500, "the grid is not visible");

    if !check_indexed_state(instance, device, queue, *scene) return false;
    if !check_recorder_contracts(*scene) return false;

    // Writing the camera uniform changes the image without touching the bundle.
    record := scene.bundle.record;
    builds := scene.bundle_builds;
    support.orbit_zoom(*scene.camera, 4.0);
    check(draw_scene(*scene, bundle_target.native_view, 192, 192), "camera replay failed");
    moved_pixels := read_texture(instance, device, queue, bundle_target, 192, 192);
    defer array_free(moved_pixels);
    check(different_pixels(bundle_pixels, moved_pixels) > 200, "camera write did not change the frame");
    check(scene.bundle.record == record && scene.bundle_builds == builds,
          "a camera write rebuilt the bundle");

    // A size-only resize recreates the depth attachment and not the bundle.
    resized, resized_ok := create_target(*scene.root, 256, 128, .RGBA8Unorm);
    defer tgpu.release(*resized);
    if !check(resized_ok, "resize target failed") return false;
    check(draw_scene(*scene, resized.native_view, 256, 128), "resized frame failed");
    check(scene.depth.width == 256 && scene.depth.height == 128, "resize kept a stale depth texture");
    check(scene.bundle.record == record && scene.bundle_builds == builds,
          "a size change rebuilt the bundle");

    // A failed depth creation keeps the previous attachment.
    depth_before := scene.depth.native_view;
    check(!ensure_depth(*scene, -1, 10), "an invalid depth size was accepted");
    check(scene.depth.root && scene.depth.native_view == depth_before,
          "a failed depth creation replaced the previous attachment");
    check(draw_scene(*scene, resized.native_view, 256, 128), "draw after a failed depth creation failed");

    // A new cube count builds exactly one replacement and keeps the live ledger level.
    before_live: s64;
    #if tgpu.LEDGER_DEBUG {
        before_live = tgpu.rootLiveCount(*scene.root);
    }
    check(set_cube_count(*scene, 8192), "count replacement failed");
    check(scene.bundle_builds == builds + 1 && scene.bundle.draw_count == 8192,
          "count replacement did not rebuild once");
    check(draw_scene(*scene, resized.native_view, 256, 128), "replacement frame failed");
    check(set_cube_count(*scene, 8192), "same-count call failed");
    check(scene.bundle_builds == builds + 1, "an unchanged count rebuilt the bundle");
    #if tgpu.LEDGER_DEBUG {
        check(tgpu.rootLiveCount(*scene.root) == before_live,
              "count replacement changed the live ledger count");
    }

    // A rejected replacement leaves the previous scene usable.
    rejected := scene.bundle.record;
    check(!set_cube_count(*scene, 2048), "an unsupported count was accepted");
    check(scene.bundle.record == rejected, "a rejected replacement changed the bundle");
    check(draw_scene(*scene, resized.native_view, 256, 128), "scene after a rejected replacement failed");

    // A failed rebuild keeps the current pipeline and bundle.
    pipeline_before := scene.pipeline.pipeline;
    bundle_before := scene.bundle.record;
    builds_before := scene.bundle_builds;
    check(!rebuild_for_format(*scene, .Undefined), "an undefined format rebuild was accepted");
    check(scene.pipeline.pipeline == pipeline_before && scene.bundle.record == bundle_before &&
          scene.bundle_builds == builds_before,
          "a failed rebuild replaced the live pipeline or bundle");
    check(draw_scene(*scene, resized.native_view, 256, 128), "draw after a failed rebuild failed");

    // A new pass signature rebuilds the pipeline and bundle once.
    builds = scene.bundle_builds;
    record = scene.bundle.record;
    check(rebuild_for_format(*scene, .BGRA8Unorm), "format rebuild failed");
    check(scene.bundle_builds == builds + 1 && scene.bundle.record != record,
          "format change did not rebuild the bundle exactly once");
    bgra_target, bgra_ok := create_target(*scene.root, 192, 192, .BGRA8Unorm);
    defer tgpu.release(*bgra_target);
    if !check(bgra_ok, "BGRA target failed") return false;
    check(draw_scene(*scene, bgra_target.native_view, 192, 192), "BGRA frame failed");

    // The bundle rejects incompatible pass signatures and released dependencies.
    encoder := wgpuDeviceCreateCommandEncoder(device, null);
    if check(encoder != null, "probe encoder failed") {
        color: WGPURenderPassColorAttachment;
        color.view = resized.native_view;
        color.loadOp = .Clear;
        color.storeOp = .Store;
        desc: WGPURenderPassDescriptor;
        desc.colorAttachmentCount = 1;
        desc.colorAttachments = *color;
        pass := wgpuCommandEncoderBeginRenderPass(encoder, *desc);
        if check(pass != null, "probe pass failed") {
            check(!tgpu.executeRenderBundle(pass, *scene.bundle, .RGBA8Unorm, DEPTH_FORMAT),
                  "a wrong colour format was accepted");
            check(!tgpu.executeRenderBundle(pass, *scene.bundle, .BGRA8Unorm, .Depth32Float),
                  "a wrong depth format was accepted");
            check(!tgpu.executeRenderBundle(pass, *scene.bundle, .BGRA8Unorm, DEPTH_FORMAT, 4),
                  "a wrong sample count was accepted");
            wgpuRenderPassEncoderEnd(pass);
            wgpuRenderPassEncoderRelease(pass);
        }
        wgpuCommandEncoderRelease(encoder);
    }

    // A bundle rejects a recording whose resources were released underneath it.
    stale_encoder := wgpuDeviceCreateCommandEncoder(device, null);
    if check(stale_encoder != null, "stale encoder failed") {
        stale_color: WGPURenderPassColorAttachment;
        stale_color.view = resized.native_view;
        stale_color.loadOp = .Clear;
        stale_color.storeOp = .Store;
        stale_desc: WGPURenderPassDescriptor;
        stale_desc.colorAttachmentCount = 1;
        stale_desc.colorAttachments = *stale_color;
        stale_pass := wgpuCommandEncoderBeginRenderPass(stale_encoder, *stale_desc);
        if check(stale_pass != null, "stale pass failed") {
            tgpu.release(*scene.cube_group);
            check(!tgpu.executeRenderBundle(stale_pass, *scene.bundle, .BGRA8Unorm, DEPTH_FORMAT),
                  "a bundle with a released group was executed");
            wgpuRenderPassEncoderEnd(stale_pass);
            wgpuRenderPassEncoderRelease(stale_pass);
        }
        wgpuCommandEncoderRelease(stale_encoder);
    }

    // A copy of the bundle keeps its native handle but observes the release through the root record.
    alias := scene.bundle;
    tgpu.release(*scene.bundle);
    scene.has_bundle = false;
    check(!scene.bundle.native_bundle, "released bundle kept its native handle");
    check(alias.native_bundle != null, "a bundle alias lost its native handle on release");

    alias_encoder := wgpuDeviceCreateCommandEncoder(device, null);
    if check(alias_encoder != null, "alias encoder failed") {
        alias_color: WGPURenderPassColorAttachment;
        alias_color.view = resized.native_view;
        alias_color.loadOp = .Clear;
        alias_color.storeOp = .Store;
        alias_desc: WGPURenderPassDescriptor;
        alias_desc.colorAttachmentCount = 1;
        alias_desc.colorAttachments = *alias_color;
        alias_pass := wgpuCommandEncoderBeginRenderPass(alias_encoder, *alias_desc);
        if check(alias_pass != null, "alias pass failed") {
            check(!tgpu.executeRenderBundle(alias_pass, *alias, .BGRA8Unorm, DEPTH_FORMAT),
                  "a released bundle alias was executed");
            wgpuRenderPassEncoderEnd(alias_pass);
            wgpuRenderPassEncoderRelease(alias_pass);
        }
        wgpuCommandEncoderRelease(alias_encoder);
    }

    return true;
}

// A valid indexed recording and direct draw with the same image; missing and out-of-range cases.
check_indexed_state :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                        scene: *Scene) -> bool {
    indices: [36] u16;
    for index: 0..35 indices[index] = cast(u16) index;

    index_buffer, buffer_ok := tgpu.createIndexBuffer(*scene.root, indices);
    defer tgpu.release(*index_buffer);
    if !check(buffer_ok, "index buffer creation failed") return false;

    state := tgpu.withIndexBuffer(scene.draw_state, index_buffer);
    if !check(state.has_index_buffer, "indexed state was not prepared") return false;

    recorder, recorder_ok := tgpu.beginRenderBundle(*scene.root, state.pipeline.color_format,
                                                    DEPTH_FORMAT);
    if !check(recorder_ok, "indexed bundle recorder failed") return false;

    recorded := tgpu.recorderBindState(*recorder, state) &&
                tgpu.recorderDrawIndexed(*recorder, 36, 1, 0, 0, INDEXED_INSTANCE);
    bundle, bundle_ok := tgpu.finishRenderBundle(*recorder);
    if !recorded || !check(bundle_ok, "indexed bundle finish failed") return false;
    defer tgpu.release(*bundle);

    index_target, target_ok := create_target(*scene.root, 192, 192, .RGBA8Unorm);
    defer tgpu.release(*index_target);
    direct_target, direct_ok := create_target(*scene.root, 192, 192, .RGBA8Unorm);
    defer tgpu.release(*direct_target);
    if !check(target_ok && direct_ok, "indexed targets failed") return false;

    if !check(draw_indexed_frame(scene, index_target.native_view, 192, 192, state, *bundle),
              "indexed bundle frame failed") return false;
    if !check(draw_indexed_frame(scene, direct_target.native_view, 192, 192, state, null),
              "indexed direct frame failed") return false;

    bundle_pixels := read_texture(instance, device, queue, index_target, 192, 192);
    defer array_free(bundle_pixels);
    direct_pixels := read_texture(instance, device, queue, direct_target, 192, 192);
    defer array_free(direct_pixels);
    check(different_pixels(bundle_pixels, direct_pixels) == 0,
          "indexed bundle and direct frames differ");
    check(non_background_pixels(bundle_pixels) > 0, "the indexed draw is not visible");

    // A non-indexed state rejects an indexed draw without touching the encoder.
    missing, missing_ok := tgpu.beginRenderBundle(*scene.root, .RGBA8Unorm, DEPTH_FORMAT);
    if check(missing_ok, "missing-index recorder failed") {
        check(tgpu.recorderBindState(*missing, scene.draw_state), "missing-index bind failed");
        check(!tgpu.recorderDrawIndexed(*missing, 36, 1, 0, 0, 0),
              "an indexed draw without an index buffer was accepted");
        tgpu.releaseRenderRecorder(*missing);
    }

    out_of_range, range_ok := tgpu.beginRenderBundle(*scene.root, .RGBA8Unorm, DEPTH_FORMAT);
    if check(range_ok, "range recorder failed") {
        check(tgpu.recorderBindState(*out_of_range, state), "range bind failed");
        check(!tgpu.recorderDrawIndexed(*out_of_range, 40, 1, 0, 0, 0),
              "an out-of-range indexed draw was accepted");
        tgpu.releaseRenderRecorder(*out_of_range);
    }

    return true;
}

draw_indexed_frame :: (scene: *Scene, color_view: WGPUTextureView, width, height: s32,
                       state: tgpu.Draw_State, bundle: *tgpu.Render_Bundle) -> bool {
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

    encoder := wgpuDeviceCreateCommandEncoder(scene.root.device, null);
    if !encoder return false;
    defer wgpuCommandEncoderRelease(encoder);

    pass := wgpuCommandEncoderBeginRenderPass(encoder, *desc);
    if !pass return false;

    recorded := false;

    if bundle {
        recorded = tgpu.executeRenderBundle(pass, bundle, state.pipeline.color_format,
                                            DEPTH_FORMAT, 1);
    } else {
        recorder := tgpu.recorderForPass(pass);
        recorded = tgpu.recorderBindState(*recorder, state) &&
                   tgpu.recorderDrawIndexed(*recorder, 36, 1, 0, 0, INDEXED_INSTANCE);
    }

    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);
    if !recorded return false;

    commands := wgpuCommandEncoderFinish(encoder, null);
    if !commands return false;
    defer wgpuCommandBufferRelease(commands);
    wgpuQueueSubmit(scene.root.queue, 1, *commands);

    return true;
}

// Recorder ownership and one-state rules.
check_recorder_contracts :: (scene: *Scene) -> bool {
    one, one_ok := tgpu.beginRenderBundle(*scene.root, .RGBA8Unorm, DEPTH_FORMAT);
    if check(one_ok, "one-state recorder failed") {
        check(tgpu.recorderBindState(*one, scene.draw_state), "one-state bind failed");
        check(!tgpu.recorderBindState(*one, scene.draw_state),
              "a second prepared state was accepted");
        empty_bundle, empty_ok := tgpu.finishRenderBundle(*one);
        check(empty_ok && empty_bundle.draw_count == 0,
              "a recorder with one bound state could not finish");
        if empty_ok tgpu.release(*empty_bundle);
    }

    mismatched, mismatch_ok := tgpu.beginRenderBundle(*scene.root, .BGRA8Unorm, DEPTH_FORMAT);
    if check(mismatch_ok, "mismatch recorder failed") {
        check(!tgpu.recorderBindState(*mismatched, scene.draw_state),
              "a pipeline with the wrong colour format was recorded");
        tgpu.releaseRenderRecorder(*mismatched);
    }

    foreign: Scene;
    defer deinit_scene(*foreign);
    if !check(init_scene(*foreign, scene.root.device), "foreign root failed") return false;
    if !check(init_resources(*foreign, DEFAULT_CUBE_COUNT, true, .RGBA8Unorm),
              "foreign scene failed") return false;

    cross, cross_ok := tgpu.beginRenderBundle(*foreign.root, .RGBA8Unorm, DEPTH_FORMAT);
    if check(cross_ok, "foreign recorder failed") {
        check(!tgpu.recorderBindState(*cross, scene.draw_state),
              "a state from another root was recorded");
        tgpu.releaseRenderRecorder(*cross);
    }

    return true;
}

check_input_gesture :: () {
    camera := support.orbit_start(xyz(0, 10, 30), xyz(0, 0, 0), 1,
                                  .{ min_radius = 5, max_radius = 100 });
    input: Render_Bundle_Input;
    check(input.native_drag.allowed_buttons == 5,
          "the right button is still captured by the drag");

    down := support.Pointer_Event.{ kind = .DOWN, source = .MOUSE, pointer_id = 1, x = 10, y = 10,
                                    buttons = support.POINTER_LEFT, button = 0 };
    render_bundle_pointer_event(*input, *camera, down);
    yaw := camera.yaw;

    move := support.Pointer_Event.{ kind = .MOVE, source = .MOUSE, pointer_id = 1, x = 20, y = 10,
                                    buttons = support.POINTER_LEFT };
    render_bundle_pointer_event(*input, *camera, move);
    check(camera.yaw != yaw, "primary drag did not orbit");

    up := support.Pointer_Event.{ kind = .UP, source = .MOUSE, pointer_id = 1, x = 20, y = 10,
                                  buttons = 0, button = 0 };
    render_bundle_pointer_event(*input, *camera, up);
    check(!input.drag.active, "release during a skipped frame left the drag active");

    yaw = camera.yaw;
    move.x = 30;
    render_bundle_pointer_event(*input, *camera, move);
    check(camera.yaw == yaw, "a detached hover orbited");

    render_bundle_pointer_event(*input, *camera, down);
    render_bundle_pointer_event(*input, *camera, move);
    check(input.drag.active && camera.yaw != yaw, "a fresh press did not resume the drag");

    right_down := support.Pointer_Event.{ kind = .DOWN, source = .MOUSE, pointer_id = 1, x = 30,
                                          y = 10, buttons = support.POINTER_RIGHT, button = 2 };
    render_bundle_pointer_event(*input, *camera, right_down);
    check(input.button == support.POINTER_LEFT, "a right press took the gesture");
}

create_target :: (root: *tgpu.Root, width, height: s32, format: WGPUTextureFormat) -> texture: tgpu.Texture, success: bool {
    return tgpu.createTexture(root, .{
        width = width, height = height, format = format,
        usage = .RenderAttachment | .CopySrc,
        label = "render-bundle smoke target",
    });
}

read_texture :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue, texture: tgpu.Texture,
                 width, height: s32) -> [] u8 {
    return webgpu_read_texture(instance, device, queue, texture.native_texture, width, height);
}

different_pixels :: (a, b: [] u8) -> s64 {
    differing: s64;

    for index: 0..a.count / 4 - 1 {
        if a[index * 4 + 0] != b[index * 4 + 0] ||
           a[index * 4 + 1] != b[index * 4 + 1] ||
           a[index * 4 + 2] != b[index * 4 + 2] differing += 1;
    }

    return differing;
}

non_background_pixels :: (pixels: [] u8) -> s64 {
    count: s64;

    for index: 0..pixels.count / 4 - 1 {
        // The clear is peach (255, 217, 189); anything else is a cube or its shading.
        if pixels[index * 4 + 0] != 255 || pixels[index * 4 + 1] != 217 ||
           pixels[index * 4 + 2] != 189 count += 1;
    }

    return count;
}

check_geometry :: () {
    vertices := create_cube_geometry();
    defer array_free(vertices);

    check(vertices.count == VERTS_PER_CUBE, "cube vertex count differs");
    if vertices.count != VERTS_PER_CUBE return;

    face_normals: [6][3] float = .[
        float.[0, 0, 1], float.[0, 0, -1], float.[0, 1, 0],
        float.[0, -1, 0], float.[1, 0, 0], float.[-1, 0, 0],
    ];

    for face: 0..5 {
        for vertex: 0..5 {
            actual := vertices[face * 6 + vertex].normal;
            expected := face_normals[face];
            check(actual.x == expected[0] && actual.y == expected[1] && actual.z == expected[2],
                  "face % vertex % normal differs", face, vertex);
        }
    }

    check(vertices[0].position.x == -0.5 && vertices[0].position.y == -0.5 &&
          vertices[0].position.z == 0.5, "first vertex position differs");
    check(vertices[VERTS_PER_CUBE - 1].position.x == -0.5 &&
          vertices[VERTS_PER_CUBE - 1].position.y == 0.5 &&
          vertices[VERTS_PER_CUBE - 1].position.z == -0.5,
          "last vertex position differs");
}

check_layouts :: () {
    layout, layout_ok := tgpu.storageLayout(Cube);
    defer tgpu.release(*layout);
    check(layout_ok, "Cube storage layout failed");
    if layout_ok {
        check(layout.size == 64 && layout.array_stride == 64 && layout.fields.count == 1 &&
              layout.fields[0].offset == 0 && layout.fields[0].wgsl_type == "mat4x4f" &&
              tgpu.storageLayoutIsDirect(*layout, size_of(Cube)),
              "Cube storage layout differs");
    }

    camera := camera_record();
    check(camera.stride == 80 && camera.field_count == 2 && camera.fields[0].offset == 0 &&
          camera.fields[1].offset == 16 && camera.fields[1].kind == .MAT4X4F,
          "Camera record differs");

    terrain := terrain_record();
    check(terrain.stride == 8 && terrain.align == 4 && terrain.field_count == 2 &&
          terrain.fields[1].offset == 4, "TerrainParams record differs");

    check(524_288 * 64 == 33_554_432, "maximum matrix payload differs");
}

check_grids :: () {
    square := generate_cubes(1024);
    defer array_free(square);
    if check(square.count == 1024, "square cube count differs") {
        scale := TERRAIN_SIZE / 32.0;
        check_close(square[0].model.values[12], -25.0 + scale * 0.5, 0.0001, "grid first x");
        check_close(square[0].model.values[14], -25.0 + scale * 0.5, 0.0001, "grid first z");
        check_close(square[31].model.values[12], 25.0 - scale * 0.5, 0.0001, "grid row end x");
        check_close(square[31].model.values[13], 0.0, 0.0001, "grid row end y");
        check_close(square[0].model.values[0], scale, 0.0001, "grid scale");
    }

    non_square := generate_cubes(8192);
    defer array_free(non_square);
    if check(non_square.count == 8192, "non-square cube count differs") {
        grid_res := 91;
        scale := TERRAIN_SIZE / cast(float) grid_res;
        last_x := cast(float) (8191 % grid_res) * scale - 25.0 + scale * 0.5;
        last_z := cast(float) (8191 / grid_res) * scale - 25.0 + scale * 0.5;
        check_close(non_square[8191].model.values[12], last_x, 0.0001, "non-square last x");
        check_close(non_square[8191].model.values[14], last_z, 0.0001, "non-square last z");
    }
}

// The shader's hashed value noise, sampled on the GPU and beside a CPU implementation.
check_noise :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    root, root_ok := tgpu.initFromDevice(device);
    if !check(root_ok, "noise root failed") return false;
    defer tgpu.destroy(*root);

    results, results_ok := tgpu.createMutable(*root, Noise_Probe, 8);
    defer tgpu.release(*results.buffer);
    if !check(results_ok, "noise storage failed") return false;

    resources := Probe_Resources.{ results = results };

    pipeline, pipeline_ok := tgpu.createGuardedComputePipeline(*root, NOISE_PROBE_SOURCE, "update", *resources);
    if !check(pipeline_ok, "noise pipeline failed") return false;
    defer tgpu.release(*pipeline);

    if !check(tgpu.dispatchThreads(pipeline, 8), "noise dispatch failed") return false;

    bytes, read_ok := read_buffer(instance, device, queue, results.buffer.native_buffer,
                                  results.buffer.byte_size);
    defer array_free(bytes);
    if !check(read_ok, "noise readback failed") return false;

    expected: [8] float = .[
        -0.9375, -0.2292845, 0.1799861, 0.3865059,
        0.0679671, -0.2149417, -0.4527669, 0.1259460,
    ];

    for index: 0..7 {
        gpu_value := float_at(bytes, index);
        check_close(gpu_value, expected[index], 0.02, tprint("GPU noise % ", index));
        check_close(cpu_fbm(probe_coord(index)), expected[index], 0.001,
                    tprint("CPU noise %", index));
    }

    return true;
}

probe_coord :: (index: s64) -> Vector2 {
    coords: [8] Vector2 = .[
        Vector2.{ 0.0, 0.0 },
        Vector2.{ 0.5, 0.5 },
        Vector2.{ -1.25, 2.75 },
        Vector2.{ 3.1, -0.4 },
        Vector2.{ -4.2, -3.7 },
        Vector2.{ 7.25, 0.125 },
        Vector2.{ -0.001, 0.999 },
        Vector2.{ 12.5, -8.25 },
    ];
    return coords[index];
}

// The shader's integer lattice hash; coordinates are cell indices, so the cast is exact.
cpu_hash21 :: (x, y: float) -> float {
    signed_x := cast(s32) x;
    signed_y := cast(s32) y;
    cell_x := cast(u32) (cast(s64) signed_x & cast(s64) 0xFFFF_FFFF);
    cell_y := cast(u32) (cast(s64) signed_y & cast(s64) 0xFFFF_FFFF);
    h := (cell_x * 0x1f1f_1f1f) ^ (cell_y * 0x85eb_ca6b);
    h ^= (h >> 13);
    h *= 0xc2b2_ae35;
    h ^= (h >> 16);
    return cast(float) h / 4_294_967_296.0;
}

cpu_value_noise :: (x, y: float) -> float {
    cell_x := floor(x);
    cell_y := floor(y);
    f_x := x - cell_x;
    f_y := y - cell_y;
    u_x := f_x * f_x * (3.0 - 2.0 * f_x);
    u_y := f_y * f_y * (3.0 - 2.0 * f_y);

    a := cpu_hash21(cell_x, cell_y);
    b := cpu_hash21(cell_x + 1.0, cell_y);
    c := cpu_hash21(cell_x, cell_y + 1.0);
    d := cpu_hash21(cell_x + 1.0, cell_y + 1.0);

    bottom := a + (b - a) * u_x;
    top := c + (d - c) * u_x;
    return (bottom + (top - bottom) * u_y) * 2.0 - 1.0;
}

cpu_fbm :: (p: Vector2) -> float {
    value := cpu_value_noise(p.x, p.y) * 0.5;
    value += cpu_value_noise(p.x * 2.0, p.y * 2.0) * 0.25;
    value += cpu_value_noise(p.x * 4.0, p.y * 4.0) * 0.125;
    value += cpu_value_noise(p.x * 8.0, p.y * 8.0) * 0.0625;
    return value;
}

float_at :: (bytes: [] u8, index: s64) -> float {
    value: float;
    memcpy(*value, bytes.data + index * 4, 4);
    return value;
}

read_buffer :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue, buffer: WGPUBuffer,
                byte_size: u64) -> bytes: [..] u8, success: bool {
    staging_desc: WGPUBufferDescriptor;
    staging_desc.size = byte_size;
    staging_desc.usage = .MapRead | .CopyDst;
    staging := wgpuDeviceCreateBuffer(device, *staging_desc);
    if !staging return bytes, false;
    defer wgpuBufferRelease(staging);

    encoder := wgpuDeviceCreateCommandEncoder(device, null);
    if !encoder return bytes, false;
    defer wgpuCommandEncoderRelease(encoder);

    wgpuCommandEncoderCopyBufferToBuffer(encoder, buffer, 0, staging, 0, byte_size);
    commands := wgpuCommandEncoderFinish(encoder, null);
    if !commands return bytes, false;
    defer wgpuCommandBufferRelease(commands);
    wgpuQueueSubmit(queue, 1, *commands);

    if !webgpu_map_buffer(instance, staging, .Read, 0, byte_size) return bytes, false;
    mapped := wgpuBufferGetConstMappedRange(staging, 0, byte_size);
    if !mapped {
        wgpuBufferUnmap(staging);
        return bytes, false;
    }
    array_resize(*bytes, cast(s64) byte_size);
    memcpy(bytes.data, mapped, cast(s64) byte_size);
    wgpuBufferUnmap(staging);

    return bytes, true;
}

check_close :: (actual, expected, epsilon: float, message: string) -> bool {
    return check(abs(actual - expected) <= epsilon, "%: % vs %", message, actual, expected);
}

check :: (ok: bool, message: string, args: ..Any) -> bool {
    checks += 1;
    if !ok {
        failures += 1;
        print("FAIL: %\n", tprint(message, ..args));
    }
    return ok;
}
