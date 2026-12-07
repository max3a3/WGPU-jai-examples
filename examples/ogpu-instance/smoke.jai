#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "Math";
#import "Extensions/WebGPU";
support :: #import "Example_Support";
#load "instancing-picking.jai";
#load "input.jai";

checks, failures: s64;

main :: () {
    ok := run_smoke();
    report := make_leak_report();
    count, bytes: s64;
    for summary: report.sorted_summaries {
        count += summary.count;
        bytes += summary.bytes;
    }
    if count != 0 log_leak_report(report);
    print("ogpu instancing picking smoke memory: % allocations, % bytes leaked\n", count, bytes);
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
    print("ogpu instancing picking smoke: % checks, % failed\n", checks, failures);
    return ok && failures == 0;
}

run_checks :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    offsets: [..] ogpu.Vec4;
    randoms: [..] ogpu.Vec4;
    defer array_free(offsets);
    defer array_free(randoms);
    array_resize(*offsets, INSTANCE_COUNT);
    array_resize(*randoms, INSTANCE_COUNT);

    // Every instance starts far off-axis so only the fixed records below can appear at the centre.
    for index: 0..INSTANCE_COUNT - 1 {
        offsets[index] = .{ cast(float) (index + 4) * 5.0, 0, 0, 0 };
        randoms[index] = .{ 0.5, 0.5, 0.5, 0 };
    }
    // Overlapping pair at the origin; instance 0 has no rotation at time 0, so the front face
    // normal is (0, 0, 1) and its hit colour has red ~= 128.
    offsets[0] = .{ 0, 0, 0, 0 };
    randoms[0] = .{ 0, 0.5, 0, 0 };
    offsets[2] = .{ 0, 0, 0, 0 };
    randoms[2] = .{ 0.2, 0.5, 0.3, 0 };
    offsets[3] = .{ 3, 0, 0, 0 };
    // Smallest scale (0.9): world half-extent is 0.09.
    offsets[4] = .{ 10, 0, 0, 0 };
    randoms[4] = .{ 0.5, 0.0, 0.5, 0 };

    client: Instancing_Picking;
    defer deinit(*client);
    if !check(init(*client, .{ device = device, queue = queue, format = .RGBA8Unorm },
                   320, 240, 36, offsets, randoms), "client init failed") return false;
    check_structure(*client);
    if !check_culling(*client) return false;
    if !check_compute_ownership(*client) return false;
    if !check_gesture_ownership(*client) return false;

    // Cursor NDC is relative to the client extent, so a 2x drawable does not shift it.
    sizes: [2][2]s32 = .[ .[800, 600], .[1600, 1200] ];
    for size: sizes {
        width := size[0];
        height := size[1];
        x, y, valid := cursor_ndc(cast(float) width / 2, cast(float) height / 2, width, height);
        check(valid && x == 0.0 && y == 0.0, "the client centre did not map to NDC (0, 0) at % x %",
              width, height);
        x, y, valid = cursor_ndc(0, 0, width, height);
        check(valid && x == -1.0 && y == 1.0, "the client corner did not map to NDC (-1, 1) at % x %",
              width, height);
    }
    _, _, valid := cursor_ndc(10, 10, 0, 600);
    check(!valid, "an invalid client extent produced an NDC sample");

    // A short fixture pair is a setup error, not a silent random scene.
    bad_client: Instancing_Picking;
    defer deinit(*bad_client);
    short_fixture: [..] ogpu.Vec4;
    defer array_free(short_fixture);
    array_resize(*short_fixture, 1, initialize = true);
    check(!init(*bad_client, .{ device = device, queue = queue, format = .RGBA8Unorm },
               320, 240, 36, short_fixture, short_fixture),
          "a short fixture pair was accepted");

    // Direct kernel oracle checks, independent of the render frame.
    cases: [8] Pick_Case = .[
        .{ label = "overlapping hits", origin = .{ 0, 0, 5 }, direction = .{ 0, 0, -1 } },
        .{ label = "miss", origin = .{ 50, 0, 5 }, direction = .{ 0, 0, -1 } },
        .{ label = "origin inside", origin = .{ 0, 0, 0 }, direction = .{ 0, 1, 0 } },
        .{ label = "offset hit", origin = .{ 3, 0, 5 }, direction = .{ 0, 0, -1 } },
        .{ label = "scaled hit", origin = .{ 10.085, 0, 5 }, direction = .{ 0, 0, -1 } },
        .{ label = "scaled miss", origin = .{ 10.095, 0, 5 }, direction = .{ 0, 0, -1 } },
        .{ label = "parallel inside", origin = .{ 0.05, -5, 0.05 }, direction = .{ 0, 1, 0 } },
        .{ label = "parallel outside", origin = .{ 0.5, -5, 0 }, direction = .{ 0, 1, 0 } },
    ];

    first_gpu: [INSTANCE_COUNT] float;
    for pick_case, pick_case_index: cases {
        gpu: [INSTANCE_COUNT] float;
        if !check(run_direct_pick(instance, device, queue, *client, pick_case.origin,
                                  pick_case.direction, gpu.data), "'%' dispatch failed",
                  pick_case.label) return false;
        for index: 0..INSTANCE_COUNT - 1 {
            expected := cpu_hit(pick_case.origin, pick_case.direction, offsets[index], randoms[index]);
            actual := gpu[index] > 0.5;
            check(gpu[index] == 0.0 || gpu[index] == 1.0,
                  "'%' instance % wrote % instead of a 0/1 flag", pick_case.label, index, gpu[index]);
            check(actual == expected, "'%' instance %: gpu % expected %",
                  pick_case.label, index, actual, expected);
        }
        if pick_case_index == 0 first_gpu = gpu;
    }
    check(first_gpu[0] == 1.0 && first_gpu[2] == 1.0 && first_gpu[1] == 0.0,
          "overlapping fixtures did not set both hit flags");

    // Exact parallel boundary: the inverse-direction arithmetic can produce 0 * infinity. Probe it
    // separately and record the value instead of demanding oracle agreement.
    boundary: [INSTANCE_COUNT] float;
    if !check(run_direct_pick(instance, device, queue, *client, .{ 0.1, -5, 0 },
                              .{ 0, 1, 0 }, boundary.data), "boundary dispatch failed") return false;
    boundary_expected := cpu_hit(.{ 0.1, -5, 0 }, .{ 0, 1, 0 }, offsets[0], randoms[0]);
    _ := boundary[0] > 0.5;
    print("ogpu instancing picking: exact parallel boundary (recorded, not asserted) gpu % oracle %\n",
          boundary[0], boundary_expected);
    check(boundary[0] == 0.0 || boundary[0] == 1.0, "boundary wrote an invalid flag");

    // A stationary cursor still recasts: a hit frame followed by a miss clears the earlier flags.
    ogpu.renderer_set_time(*client.renderer, 0.0, 1.0 / 60.0);
    target, target_ok := ogpu.create_offscreen_target(*client.renderer.gpu, .{ width = 320, height = 240 });
    if !check(target_ok, "offscreen target failed") return false;
    defer ogpu.destroy_offscreen_target(*target);

    dispatches := client.kernel.dispatches;
    passes := client.renderer.passes;
    submits := client.renderer.submits;
    presents := client.renderer.presents;

    handle_move(*client, 160, 120);
    check(update(*client, *target) == .DRAWN, "hit frame failed");
    check(client.kernel.dispatches == dispatches + 1 && client.renderer.passes == passes + 1 &&
          client.renderer.submits == submits + 1 && client.renderer.presents == presents,
          "hit frame counters differ");
    hits_after_hit: [INSTANCE_COUNT] float;
    if !check(read_hits(instance, device, queue, *client, hits_after_hit.data), "hit readback failed") return false;
    check(hits_after_hit[0] == 1.0 && hits_after_hit[2] == 1.0, "hit frame did not mark the pair");

    hit_pixels := webgpu_read_texture(instance, device, queue, target.texture, target.width, target.height);
    defer array_free(hit_pixels);
    center := ((target.height / 2) * target.width + target.width / 2) * 4;
    check(is_white(pixels_at(hit_pixels, 0)), "hit frame background is not opaque white");
    check(hit_pixels[center] > 100, "hit cube did not use the normals palette (red %)",
          hit_pixels[center]);

    handle_move(*client, -10000, -10000);
    check(update(*client, *target) == .DRAWN, "miss frame failed");
    miss_pixels := webgpu_read_texture(instance, device, queue, target.texture, target.width, target.height);
    defer array_free(miss_pixels);
    check(miss_pixels[center] < 80, "miss cube is not cyan (red %)", miss_pixels[center]);
    check(miss_pixels[center] != hit_pixels[center], "hit and miss frames look the same");

    hits_after_miss: [INSTANCE_COUNT] float;
    if !check(read_hits(instance, device, queue, *client, hits_after_miss.data), "miss readback failed") return false;
    check(hits_after_miss[0] == 0.0 && hits_after_miss[2] == 0.0,
          "a stationary cursor did not clear the earlier hit flags");

    // A stationary cursor is still recast: moving the camera changes the pick without a move event.
    handle_move(*client, 160, 120);
    check(update(*client, *target) == .DRAWN, "stationary hit frame failed");
    uploads := client.pick_uploads;
    ogpu.look_at(*client.camera, .{ 5, 0, 0 });
    check(update(*client, *target) == .DRAWN, "camera-motion frame failed");
    check(client.pick_uploads == uploads + 1, "a stationary cursor skipped the pick upload");
    hits_moved: [INSTANCE_COUNT] float;
    if !check(read_hits(instance, device, queue, *client, hits_moved.data), "camera-motion readback failed") return false;
    check(hits_moved[0] == 0.0 && hits_moved[2] == 0.0,
          "camera motion did not change a stationary cursor's pick");

    // A missing target or a failed callback discards the frame without submit or present.
    submits = client.renderer.submits;
    presents = client.renderer.presents;
    check(ogpu.renderer_render_scene(*client.renderer, *client.scene, *client.camera, null,
                                     pick_pre_render, *client) == .FAILED,
          "a null target drew");
    check(ogpu.renderer_render_scene(*client.renderer, *client.scene, *client.camera, *target,
                                     fail_pre_render, *client) == .FAILED,
          "a failed pre-render callback drew");
    check(client.renderer.submits == submits && client.renderer.presents == presents,
          "a discarded frame submitted or presented");

    // Suspension: no dispatch, pass or animation step while the extent is unusable.
    updates := client.updates;
    dispatches = client.kernel.dispatches;
    uploads = client.pick_uploads;
    check(handle_resize(*client, 0, 0) && update(*client, *target) == .SUSPENDED &&
          client.updates == updates && client.kernel.dispatches == dispatches &&
          client.pick_uploads == uploads,
          "suspended frame dispatched or consumed a step");

    // Resize replaces the depth attachment and keeps every shared allocation.
    offset_stream := client.geometry.buffers[3];
    random_stream := client.geometry.buffers[4];
    hits_buffer := client.hits.buffer;
    mesh_group := client.mesh.bind_groups[0].native_group;
    kernel_pipeline := client.kernel.pipeline;

    resized, resized_ok := ogpu.create_offscreen_target(*client.renderer.gpu, .{ width = 200, height = 120 });
    if !check(resized_ok, "resize target failed") return false;
    defer ogpu.destroy_offscreen_target(*resized);
    check(handle_resize(*client, 200, 120) && update(*client, *resized) == .DRAWN,
          "resized frame failed");
    check(client.renderer.depth_width == 200 && client.renderer.depth_height == 120,
          "resize used a stale depth attachment");
    check(client.geometry.buffers[3] == offset_stream && client.geometry.buffers[4] == random_stream &&
          client.geometry.buffers.count == 5,
          "resize rebuilt the instance streams");
    check(client.hits.buffer == hits_buffer && client.mesh.bind_groups[0].native_group == mesh_group &&
          client.kernel.pipeline == kernel_pipeline,
          "resize replaced the hit buffer, group or kernel pipeline");

    return true;
}

check_structure :: (client: *Instancing_Picking) {
    check(client.geometry.instance_count == INSTANCE_COUNT && client.geometry.index_count == 36 &&
          client.geometry.vertex_count == 24 && client.geometry.buffers.count == 5,
          "instanced box structure differs");
    for index: 0..2 {
        check(client.geometry.layouts[index].step_mode == .Vertex &&
              client.geometry.layouts[index].stride == cast(u64) (ifx index == 2 then 8 else 12),
              "base stream % differs", index);
    }
    for index: 3..4 {
        check(client.geometry.layouts[index].step_mode == .Instance &&
              client.geometry.layouts[index].stride == 16,
              "instance stream % differs", index);
        attribute := client.geometry.layouts[index].attributes[0];
        check(attribute.location == cast(u32) index && attribute.format == .Float32x4,
              "instance attribute % location/format differs", index);
    }

    check(client.shader.reflection.vertex_input_count == 5, "shader does not read 5 locations");
    for index: 0..4 {
        input := client.shader.reflection.vertex_inputs[index];
        expected := WGPUVertexFormat.Float32x3;
        if index == 2 expected = .Float32x2;
        if index >= 3 expected = .Float32x4;
        check(input.location == cast(u32) index && input.format == expected,
              "shader input % differs", index);
    }

    check(client.shader.bindings.count == 1 && client.shader.bindings[0].name == "hits" &&
          client.shader.bindings[0].buffer_kind == .STORAGE_READ &&
          client.shader.bindings[0].visibility == .Vertex &&
          client.shader.user_groups[2] == null,
          "render shader does not bind hits as vertex read-only storage in group 0 only");

    check(client.kernel.layout.entries.count == 4, "pick group does not hold four bindings");
    if client.kernel.layout.entries.count == 4 {
        check(client.kernel.layout.entries[0].buffer_kind == .UNIFORM, "binding 0 is not uniform");
        check(client.kernel.layout.entries[1].buffer_kind == .STORAGE_READ &&
              client.kernel.layout.entries[2].buffer_kind == .STORAGE_READ,
              "pick inputs are not read-only storage");
        check(client.kernel.layout.entries[3].buffer_kind == .STORAGE_READ_WRITE,
              "hits is not writable storage");
        for entry: client.kernel.layout.entries {
            check(entry.visibility == .Compute, "pick binding is not compute-visible");
        }
    }
    check(client.offsets.byte_size == INSTANCE_COUNT * 16 && client.randoms.byte_size == INSTANCE_COUNT * 16 &&
          client.hits.byte_size == INSTANCE_COUNT * 4, "storage byte sizes differ");
    check(client.offsets.buffer == client.geometry.buffers[3] &&
          client.randoms.buffer == client.geometry.buffers[4],
          "compute inputs do not share the geometry instance streams");
    check(client.camera.fov_degrees == 15 && client.camera.position.z == 15,
          "camera pose differs");

    plain, plain_ok := ogpu.create_box(*client.renderer.gpu, .{ size = BOX_SIZE });
    defer ogpu.destroy_geometry(*plain);
    check(plain_ok && plain.instance_count == 1 && plain.layout_key != client.geometry.layout_key,
          "ordinary and instanced boxes share a pipeline layout key");

    short_data: [..] float;
    long_data: [..] float;
    defer array_free(short_data);
    defer array_free(long_data);
    array_resize(*short_data, 4, initialize = true);
    array_resize(*long_data, 8, initialize = true);
    mismatched, mismatched_ok := ogpu.create_box(*client.renderer.gpu, .{
        size = BOX_SIZE,
        instance_attributes = .[
            .{ location = 3, format = .Float32x4, components = 4, data = float_bytes_view(short_data) },
            .{ location = 4, format = .Float32x4, components = 4, data = float_bytes_view(long_data) },
        ],
    });
    defer ogpu.destroy_geometry(*mismatched);
    check(!mismatched_ok, "mismatched instance counts were accepted");
}

Pick_Case :: struct {
    label: string;
    origin: ogpu.Vec3;
    direction: ogpu.Vec3;
}

Alias_Resources :: struct {
    first: ogpu.Storage_Buffer;
    second: ogpu.Storage_Buffer;
}

ALIAS_WGSL :: #string WGSL
@group(0) @binding(0) var<storage, read_write> first: array<f32>;
@group(0) @binding(1) var<storage, read_write> second: array<f32>;

@compute @workgroup_size(1) fn write_pair() {
    first[0] = second[0];
}
WGSL

// The base-mesh sphere must not cull a mesh whose geometry carries an instance stream, even when
// that stream holds a single instance that a shader offset can move into view.
check_culling :: (client: *Instancing_Picking) -> bool {
    ogpu.update_matrix_world(*client.camera, false);
    ogpu.update_frustum(*client.camera);

    plain, plain_ok := ogpu.create_box(*client.renderer.gpu, .{ size = BOX_SIZE });
    defer ogpu.destroy_geometry(*plain);
    if !check(plain_ok, "culling plain box failed") return false;

    one_data: [..] float;
    defer array_free(one_data);
    array_resize(*one_data, 4, initialize = true);
    one, one_ok := ogpu.create_box(*client.renderer.gpu, .{
        size = BOX_SIZE,
        instance_attributes = .[
            .{ location = 3, format = .Float32x4, components = 4, data = float_bytes_view(one_data) },
        ],
    });
    defer ogpu.destroy_geometry(*one);
    if !check(one_ok, "one-instance box failed") return false;
    check(one.instance_count == 1 && one.has_instance_stream,
          "one-instance geometry has no instance stream");

    plain_mesh: ogpu.Mesh;
    defer ogpu.deinit_mesh(*plain_mesh);
    if !check(ogpu.init_mesh(*plain_mesh, .{
        label = "cull plain", geometry = *plain, shader = *client.shader,
    }), "plain cull mesh failed") return false;
    ogpu.set_position(*plain_mesh.transform, .{ 1000, 0, 0 });
    ogpu.update_matrix_world(*plain_mesh.transform, false);
    check(!ogpu.camera_frustum_intersects_mesh(*client.camera, *plain_mesh),
          "an off-screen ordinary mesh was not culled");

    one_mesh: ogpu.Mesh;
    defer ogpu.deinit_mesh(*one_mesh);
    if !check(ogpu.init_mesh(*one_mesh, .{
        label = "cull one instance", geometry = *one, shader = *client.shader,
    }), "one-instance cull mesh failed") return false;
    ogpu.set_position(*one_mesh.transform, .{ 1000, 0, 0 });
    ogpu.update_matrix_world(*one_mesh.transform, false);
    check(ogpu.camera_frustum_intersects_mesh(*client.camera, *one_mesh),
          "a one-instance stream was culled by the base mesh");

    return true;
}

// Kernel ownership: a live kernel refuses a second init, and two writable names over one buffer are
// rejected instead of aliasing two shader writes into the same bytes.
check_compute_ownership :: (client: *Instancing_Picking) -> bool {
    bytes, loaded := load_asset(INSTANCING_COMPUTE_ASSET);
    defer array_free(bytes);
    if !check(loaded && bytes.count > 0, "missing compute source") return false;

    options := ogpu.Compute_Kernel_Options.{
        label = "picker re-init",
        code = cast(string) bytes,
        entry = "pick",
        cache = *client.renderer.layout_cache,
    };
    resources := Compute_Resources.{
        uniforms = client.pick_uniforms,
        offsets = client.offsets,
        randoms = client.randoms,
        hits = client.hits,
    };

    kernel: ogpu.Compute_Kernel;
    defer ogpu.destroy_compute_kernel(*kernel);
    if !check(ogpu.init_compute_kernel(*kernel, *client.renderer.gpu, options, resources),
              "second kernel init failed") return false;
    check(!ogpu.init_compute_kernel(*kernel, *client.renderer.gpu, options, resources),
          "re-initializing a live kernel was accepted");
    check(kernel.alive && kernel.pipeline != null && kernel.group.native_group != null,
          "a refused re-init damaged the live kernel");
    ogpu.destroy_compute_kernel(*kernel);
    check(ogpu.init_compute_kernel(*kernel, *client.renderer.gpu, options, resources),
          "re-init after destroy failed");
    check(kernel.alive, "re-init after destroy left the kernel dead");

    alias_kernel: ogpu.Compute_Kernel;
    defer ogpu.destroy_compute_kernel(*alias_kernel);
    alias_options := ogpu.Compute_Kernel_Options.{
        label = "alias fixture",
        code = ALIAS_WGSL,
        entry = "write_pair",
        cache = *client.renderer.layout_cache,
    };
    check(!ogpu.init_compute_kernel(*alias_kernel, *client.renderer.gpu, alias_options,
                                    Alias_Resources.{ first = client.hits, second = client.hits }),
          "two writable bindings over one buffer were accepted");
    check(!alias_kernel.alive, "the rejected alias kernel stayed alive");

    return true;
}

fail_pre_render :: (encoder: WGPUCommandEncoder, userdata: *void) -> bool {
    return false;
}

// The gesture belongs to the button that started it: an unrelated right release must not end a
// primary drag, and focus loss must.
check_gesture_ownership :: (client: *Instancing_Picking) -> bool {
    input: Instancing_Input;
    defer array_free(input.events);
    orbit := client.orbit;

    press := support.Pointer_Event.{ kind = .DOWN, source = .MOUSE, pointer_id = 1, x = 10, y = 10,
                                     buttons = support.POINTER_LEFT, button = 0 };
    instancing_pointer_event(*input, *orbit, client, press, 240);
    move := support.Pointer_Event.{ kind = .MOVE, source = .MOUSE, pointer_id = 1, x = 20, y = 10,
                                    buttons = support.POINTER_LEFT };
    instancing_pointer_event(*input, *orbit, client, move, 240);
    rotated := orbit.delta_theta;
    check(input.drag.active && rotated != 0, "a primary press did not start an orbit drag");

    right_down := support.Pointer_Event.{ kind = .DOWN, source = .MOUSE, pointer_id = 1, x = 20,
                                          y = 10, buttons = support.POINTER_RIGHT, button = 2 };
    instancing_pointer_event(*input, *orbit, client, right_down, 240);
    right_up := support.Pointer_Event.{ kind = .UP, source = .MOUSE, pointer_id = 1, x = 20, y = 10,
                                        buttons = support.POINTER_LEFT, button = 2 };
    instancing_pointer_event(*input, *orbit, client, right_up, 240);
    check(input.drag.active, "an unrelated right release ended the primary drag");

    move.x = 30;
    instancing_pointer_event(*input, *orbit, client, move, 240);
    check(orbit.delta_theta != rotated, "the primary drag stopped orbiting after the right release");

    after_right := orbit.delta_theta;
    lost := support.Pointer_Event.{ kind = .LOST_CAPTURE, source = .MOUSE, pointer_id = 1 };
    instancing_pointer_event(*input, *orbit, client, lost, 240);
    check(!input.drag.active && input.button == 0, "focus loss did not clear the gesture");

    instancing_pointer_event(*input, *orbit, client, move, 240);
    check(orbit.delta_theta == after_right, "a detached move still orbited");

    return true;
}

// Independent CPU slab test with the same instance transform as picking.wgsl.
cpu_hit :: (origin, direction: ogpu.Vec3, offset: ogpu.Vec4, random: ogpu.Vec4) -> bool {
    scale := 0.9 + random.y * 0.2;
    inv_scale := 1.0 / scale;
    rox := (origin.x - offset.x) * inv_scale;
    roy := (origin.y - offset.y) * inv_scale;
    roz := (origin.z - offset.z) * inv_scale;
    rdx := direction.x * inv_scale;
    rdy := direction.y * inv_scale;
    rdz := direction.z * inv_scale;
    h := BOX_SIZE * 0.5;

    t0x := (-h - rox) / rdx;
    t1x := (h - rox) / rdx;
    t0y := (-h - roy) / rdy;
    t1y := (h - roy) / rdy;
    t0z := (-h - roz) / rdz;
    t1z := (h - roz) / rdz;
    tminx := min(t0x, t1x);
    tmaxx := max(t0x, t1x);
    tminy := min(t0y, t1y);
    tmaxy := max(t0y, t1y);
    tminz := min(t0z, t1z);
    tmaxz := max(t0z, t1z);
    near := max(max(tminx, tminy), tminz);
    far := min(min(tmaxx, tmaxy), tmaxz);

    return far >= max(near, 0.0);
}

run_direct_pick :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                    client: *Instancing_Picking, origin, direction: ogpu.Vec3,
                    out: *float) -> bool {
    if !write_pick_uniforms(client, origin, direction) return false;

    encoder := wgpuDeviceCreateCommandEncoder(device, null);
    if !encoder return false;
    defer wgpuCommandEncoderRelease(encoder);

    pass_desc: WGPUComputePassDescriptor;
    pass := wgpuCommandEncoderBeginComputePass(encoder, *pass_desc);
    if !pass return false;
    dispatched := ogpu.compute_kernel_dispatch(*client.kernel, pass, client.pick_workgroups);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
    if !dispatched return false;

    return finish_hits_copy(instance, device, queue, client, encoder, out);
}

read_hits :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
              client: *Instancing_Picking, out: *float) -> bool {
    encoder := wgpuDeviceCreateCommandEncoder(device, null);
    if !encoder return false;
    defer wgpuCommandEncoderRelease(encoder);

    return finish_hits_copy(instance, device, queue, client, encoder, out);
}

// Copies the 80-byte hit buffer into a fresh staging buffer and maps it into `out`.
finish_hits_copy :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                     client: *Instancing_Picking, encoder: WGPUCommandEncoder, out: *float) -> bool {
    staging_desc: WGPUBufferDescriptor;
    staging_desc.size = INSTANCE_COUNT * 4;
    staging_desc.usage = .MapRead | .CopyDst;
    staging := wgpuDeviceCreateBuffer(device, *staging_desc);
    if !staging return false;
    defer wgpuBufferRelease(staging);

    wgpuCommandEncoderCopyBufferToBuffer(encoder, client.hits.buffer, 0, staging, 0, INSTANCE_COUNT * 4);
    commands := wgpuCommandEncoderFinish(encoder, null);
    if !commands return false;
    defer wgpuCommandBufferRelease(commands);
    wgpuQueueSubmit(queue, 1, *commands);

    return mapped_into(instance, staging, out);
}

mapped_into :: (instance: WGPUInstance, staging: WGPUBuffer, out: *float) -> bool {
    if !webgpu_map_buffer(instance, staging, .Read, 0, INSTANCE_COUNT * 4) return false;
    mapped := wgpuBufferGetConstMappedRange(staging, 0, INSTANCE_COUNT * 4);
    if !mapped {
        wgpuBufferUnmap(staging);
        return false;
    }
    memcpy(out, mapped, INSTANCE_COUNT * 4);
    wgpuBufferUnmap(staging);
    return true;
}

pixels_at :: (pixels: [] u8, index: s64) -> *u8 {
    return pixels.data + index * 4;
}

is_white :: (pixel: *u8) -> bool {
    return pixel[0] == 255 && pixel[1] == 255 && pixel[2] == 255;
}

check :: (ok: bool, message: string, args: ..Any) -> bool {
    checks += 1;
    if !ok {
        failures += 1;
        print("FAIL: %\n", tprint(message, ..args));
    }
    return ok;
}
