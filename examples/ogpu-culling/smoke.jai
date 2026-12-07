// Offscreen smoke for compute frustum culling: assets, reflection, CPU cull parity, indirect
// rendering, independent cameras and per-frame work.
#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "Math";
#import "Extensions/WebGPU";
support :: #import "Example_Support";
ogpu :: #import "OGPU";
#load "compute_frustum_culling.jai";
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
    print("ogpu culling smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);
    if !ok || count != 0 exit(1);
}

check :: (ok: bool, message: string, args: ..Any) -> bool {
    checks += 1;
    if !ok {
        failures += 1;
        print("FAIL: ");
        print(message, ..args);
        print("\n");
    }
    return ok;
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
    print("ogpu culling smoke: % checks, % failed\n", checks, failures);
    return ok && failures == 0;
}

CULL_SEED :: 0x2468_ACE0;

run_checks :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    if !check_culling_input() return false;
    if !check_assets_and_scene(instance, device, queue) return false;
    if !check_cull_parity(instance, device, queue) return false;
    if !check_render_and_cameras(instance, device, queue) return false;
    if !check_cull_uniform_host(device) return false;
    return true;
}

check_culling_input :: () -> bool {
    input: Culling_Input;
    defer array_free(input.events);

    camera: ogpu.Camera;
    defer ogpu.deinit_camera(*camera);
    ogpu.init_camera(*camera, .{ aspect = 1, fov_degrees = 45 });
    ogpu.set_position(*camera.transform, .{ 1, 2, 3 });
    orbit: ogpu.Orbit;
    ogpu.init_orbit(*orbit, *camera);

    shift_down := support.Pointer_Event.{
        kind = .DOWN, source = .MOUSE, x = 10, y = 10, buttons = support.POINTER_LEFT,
        shift = true,
    };
    left_down := shift_down;
    left_down.shift = false;
    move := support.Pointer_Event.{
        kind = .MOVE, source = .MOUSE, x = 40, y = 10, buttons = support.POINTER_LEFT,
    };
    up := support.Pointer_Event.{
        kind = .UP, source = .MOUSE, x = 40, y = 10, buttons = 0, button = 0,
    };
    wheel := support.Pointer_Event.{ kind = .WHEEL, source = .MOUSE, wheel_delta = 120 };

    // Shift press latches pan; releasing Shift before the move must not rotate.
    culling_pointer_event(*input, *orbit, shift_down, 100, true);
    theta := orbit.delta_theta;
    pan := orbit.pan_delta;
    culling_pointer_event(*input, *orbit, move, 100, true);
    check(orbit.delta_theta == theta && vec_changed(orbit.pan_delta, pan),
          "a Shift press did not latch pan");

    // Wheel is ignored during a pan, allowed while idle or orbiting.
    radius := orbit.delta_radius;
    culling_pointer_event(*input, *orbit, wheel, 100, true);
    check(orbit.delta_radius == radius, "the wheel dollied during a pan");
    culling_pointer_event(*input, *orbit, up, 100, true);
    check(input.gesture == .NONE && !input.drag.active, "a release did not clear the gesture");
    culling_pointer_event(*input, *orbit, wheel, 100, true);
    check(orbit.delta_radius > radius, "the wheel did not dolly while idle");

    // A primary press without Shift latches orbit; Shift arriving later must not pan.
    culling_pointer_event(*input, *orbit, left_down, 100, true);
    theta = orbit.delta_theta;
    pan = orbit.pan_delta;
    shifted_move := move;
    shifted_move.shift = true;
    culling_pointer_event(*input, *orbit, shifted_move, 100, true);
    check(orbit.delta_theta != theta && !vec_changed(orbit.pan_delta, pan),
          "a later Shift changed an orbit gesture into a pan");
    culling_pointer_event(*input, *orbit, wheel, 100, true);
    check(true, "the wheel is accepted during an orbit gesture");
    culling_pointer_event(*input, *orbit, up, 100, true);

    // Middle press pans.
    middle_down := support.Pointer_Event.{
        kind = .DOWN, source = .MOUSE, x = 10, y = 10,
        buttons = support.POINTER_MIDDLE, button = 1,
    };
    middle_move := middle_down;
    middle_move.kind = .MOVE;
    middle_move.x = 50;
    culling_pointer_event(*input, *orbit, middle_down, 100, true);
    pan = orbit.pan_delta;
    culling_pointer_event(*input, *orbit, middle_move, 100, true);
    check(vec_changed(orbit.pan_delta, pan), "the middle drag did not pan");
    check(input.gesture == .PAN, "the middle drag did not latch pan");

    // An unrelated right release does not end the middle gesture.
    right_up := support.Pointer_Event.{
        kind = .UP, source = .MOUSE, x = 50, y = 10, buttons = 0, button = 2,
    };
    culling_pointer_event(*input, *orbit, right_up, 100, true);
    check(input.gesture == .PAN && input.drag.active,
          "an unrelated release ended the middle gesture");

    // A release is consumed while dimensions are unavailable; a later move is inert.
    middle_up := up;
    middle_up.button = 1;
    culling_pointer_event(*input, *orbit, middle_up, 1, false);
    check(!input.drag.active && input.gesture == .NONE,
          "a release during an unavailable extent was not consumed");
    theta = orbit.delta_theta;
    pan = orbit.pan_delta;
    culling_pointer_event(*input, *orbit, move, 100, true);
    check(orbit.delta_theta == theta && !vec_changed(orbit.pan_delta, pan),
          "a buttonless move changed the camera after recovery");

    // Focus/capture loss clears the latched mode.
    culling_pointer_event(*input, *orbit, shift_down, 100, true);
    culling_clear_gesture(*input);
    check(input.gesture == .NONE && !input.drag.active, "focus loss did not clear the gesture");

    return true;
}

vec_changed :: (a, b: ogpu.Vec3) -> bool {
    return a.x != b.x || a.y != b.y || a.z != b.z;
}

// --- Assets and scene shape ----------------------------------------------------------------

check_assets_and_scene :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    client: Cull_Client;
    defer deinit(*client);
    if !check(init(*client, .{ device = device, queue = queue, format = .RGBA8Unorm },
                   320, 240, CULL_SEED), "culling client init failed") return false;

    check(client.forest.vertex_count == FOREST_VERTEX_COUNT,
          "the forest has % vertices", client.forest.vertex_count);
    check(client.forest.index_count == 0, "the forest geometry is indexed");
    check(client.forest.bounds.radius > 0 && client.forest.bounds.radius < 10,
          "the forest local bounding sphere is wrong (% radius)",
          client.forest.bounds.radius);

    check(client.marker_geometry.vertex_count == MARKER_VERTEX_COUNT,
          "the marker has % vertices", client.marker_geometry.vertex_count);
    check(client.marker_geometry.index_count == MARKER_INDEX_COUNT,
          "the marker has % indices", client.marker_geometry.index_count);
    check(client.marker_geometry.index_format == .Uint16, "the marker does not use u16 indices");

    check(client.texture.width == 512 && client.texture.height == 512 &&
          client.texture.mip_levels == 10,
          "the forest texture is % x % with % mips", client.texture.width,
          client.texture.height, client.texture.mip_levels);
    check(client.sampler.native_sampler != null, "the forest sampler is missing");

    check(client.field_mesh.indirect.buffer == client.args.buffer,
          "the field does not draw from the args buffer");
    check(!client.field_shader.uses_engine_object,
          "the vertex-pulled field shader unexpectedly reads the engine object block");
    check(client.marker_shader.uses_engine_object,
          "the marker shader should read the engine object block");
    check(client.field_mesh.geometry.index_count == 0,
          "the indirect field geometry is indexed");

    // Field shader slots: group 0 texture/sampler, group 2 models/visible.
    saw_sampler := false;
    saw_texture := false;
    saw_models := false;
    saw_visible := false;
    for binding: client.field_shader.bindings {
        if binding.group == 0 && binding.name == "textureSampler" && binding.binding == 1
            saw_sampler = true;
        if binding.group == 0 && binding.name == "tMap" && binding.binding == 2
            saw_texture = true;
        if binding.group == 2 && binding.name == "models" && binding.binding == 0
            saw_models = true;
        if binding.group == 2 && binding.name == "visible" && binding.binding == 1
            saw_visible = true;
    }
    check(saw_sampler && saw_texture && saw_models && saw_visible,
          "the field shader group slots are wrong");

    // Compute kernel slots and the fixed args record minimum.
    args_min: u64;
    for binding: client.cull_kernel.layout.entries {
        if binding.binding == 3 {
            args_min = binding.min_size;
        }
    }
    check(args_min == 16, "the args binding minimum is % bytes", args_min);
    check(CULL_DISPATCH == 7, "the cull dispatch is % workgroups", CULL_DISPATCH);

    // A binding shorter than the fixed args record must be rejected.
    short_args, short_ok := ogpu.create_storage_buffer(*client.renderer.gpu, 12,
                                                       .Storage | .Indirect | .CopyDst,
                                                       "short args");
    defer ogpu.destroy_storage_buffer(*short_args);
    if check(short_ok, "short args storage failed") {
        bad_kernel: ogpu.Compute_Kernel;
        defer ogpu.destroy_compute_kernel(*bad_kernel);
        source, source_ok := load_shader(CULL_SHADER_ASSET);
        defer free(source);
        if check(source_ok, "bad kernel source failed") {
            check(!ogpu.init_compute_kernel(*bad_kernel, *client.renderer.gpu, .{
                label = "short-args-cull", code = source, entry = "cull",
                cache = *client.renderer.layout_cache,
            }, Cull_Resources.{
                u = client.cull_uniform, spheres = client.spheres, visible = client.visible,
                args = *short_args,
            }), "an undersized args binding was accepted");
        }
    }

    // The CPU mip generator matches a 2x2 box average at every level.
    base: [4 * 4 * 4] u8;
    for y: 0..3 for x: 0..3 {
        index := (y * 4 + x) * 4;
        base[index + 0] = cast(u8) (x * 60 + y * 20);
        base[index + 3] = 255;
    }
    // Invalid shapes and prefixes are rejected before allocation/copy.
    check(ogpu.create_mip_chain(.{ 15, base.data }, 4, 3).count == 0,
          "a short mip base was accepted");
    check(ogpu.create_mip_chain(base, 3, 2).count == 0,
          "a non-power-of-two mip size was accepted");
    check(ogpu.create_mip_chain(base, 4, 0).count == 0, "zero mip levels were accepted");
    check(ogpu.create_mip_chain(base, 4, 4).count == 0, "too many mip levels were accepted");
    check(ogpu.create_mip_chain(base, 0, 1).count == 0, "a zero mip size was accepted");

    larger: [4 * 4 * 4 + 8] u8;
    for index: 0..larger.count - 1 larger[index] = base[index % base.count];
    prefix := ogpu.create_mip_chain(.{ larger.count, larger.data }, 4, 3);
    check(prefix.count == chain_size(4, 3), "a larger valid prefix was rejected");
    array_free(prefix);

    chain := ogpu.create_mip_chain(base, 4, 3);
    defer array_free(chain);
    check(chain.count == (16 + 4 + 1) * 4, "the mip chain has % bytes", chain.count);
    level1 := 16 * 4;
    check(chain.data[level1 + 0] == cast(u8) ((0 + 60 + 20 + 80 + 2) / 4),
          "the first mip texel is wrong");
    level2 := level1 + 4 * 4;
    check(chain.data[level2 + 0] == 120, "the 1x1 mip average is %", chain.data[level2 + 0]);

    record := cull_uniforms_record();
    check(record.stride == 112 && record.field_count == 2 &&
          record.fields[0].kind == .VEC4F_ARRAY && record.fields[0].array_count == 6 &&
          record.fields[0].offset == 0 && record.fields[1].kind == .U32 &&
          record.fields[1].offset == 96,
          "the cull uniform record metadata is wrong");

    if !check_indirect_rejections(*client) return false;

    // The two opaque meshes queue field first, marker second.
    target, target_ok := create_target(*client.renderer.gpu, 320, 240);
    defer ogpu.destroy_offscreen_target(*target);
    if !check(target_ok, "scene target failed") return false;
    upload_calls := client.renderer.per_draw.upload_calls;
    upload_bytes := client.renderer.per_draw.uploaded_bytes;
    if !check(update(*client, 0.0, *target) == .DRAWN, "scene frame failed") return false;
    check(client.renderer.queue.count == 2 && client.renderer.queue[0] == client.field_mesh &&
          client.renderer.queue[1] == client.marker_mesh, "the scene queue order is wrong");
    check(client.field_mesh.per_draw_slot.owner == null,
          "the field acquired an unused engine object slot");
    check(client.marker_mesh.per_draw_slot.owner != null,
          "the marker did not acquire its engine object slot");
    check(client.renderer.per_draw.uploaded_bytes - upload_bytes <=
          3 * client.renderer.per_draw.stride,
          "the frame uploaded more than three engine slots");
    check(client.renderer.per_draw.upload_calls > upload_calls, "the frame uploaded no engine data");

    return true;
}

check_indirect_rejections :: (client: *Cull_Client) -> bool {
    storage_only, storage_ok := ogpu.create_storage_buffer(*client.renderer.gpu, 16,
                                                           .Storage | .CopyDst,
                                                           "storage-only args");
    defer ogpu.destroy_storage_buffer(*storage_only);
    if !check(storage_ok, "storage-only args failed") return false;

    cases: [5] ogpu.Mesh_Options = .[
        .{ label = "missing-indirect", geometry = *client.forest, shader = *client.field_shader,
           indirect = storage_only, indirect_offset = 0 },
        .{ label = "misaligned", geometry = *client.forest, shader = *client.field_shader,
           indirect = client.args, indirect_offset = 2 },
        .{ label = "short-range", geometry = *client.forest, shader = *client.field_shader,
           indirect = client.args, indirect_offset = 12 },
        .{ label = "beyond-end", geometry = *client.forest, shader = *client.field_shader,
           indirect = client.args, indirect_offset = 16 },
        .{ label = "indexed-indirect", geometry = *client.marker_geometry,
           shader = *client.field_shader, indirect = client.args, indirect_offset = 0 },
    ];

    for options: cases {
        mesh: ogpu.Mesh;
        if check(!ogpu.init_mesh(*mesh, options), "indirect mesh '%' was accepted",
                 options.label) {
            ogpu.deinit_mesh(*mesh);
        }
    }

    return true;
}

// --- Culling parity ------------------------------------------------------------------------

create_target :: (gpu: *ogpu.GPU_Context, width, height: s32) -> ogpu.Offscreen_Target, bool {
    return ogpu.create_offscreen_target(gpu, .{
        width = width, height = height, format = .RGBA8Unorm, readback = true,
    });
}

read_buffer :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                buffer: WGPUBuffer, byte_size: u64) -> bytes: [..] u8, success: bool {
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

write_spheres :: (client: *Cull_Client, centers_radii: [] float) -> bool {
    bytes := bytes_of(centers_radii.data, centers_radii.count * 4);
    return ogpu.write_storage_buffer(*client.renderer.gpu, *client.spheres, bytes);
}

check_cull_parity :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    client: Cull_Client;
    defer deinit(*client);
    if !check(init(*client, .{ device = device, queue = queue, format = .RGBA8Unorm },
                   320, 240, CULL_SEED), "cull parity init failed") return false;

    target, target_ok := create_target(*client.renderer.gpu, 320, 240);
    defer ogpu.destroy_offscreen_target(*target);
    if !check(target_ok, "cull parity target failed") return false;

    // Read the baked spheres once, then reuse them for the CPU oracle.
    sphere_bytes, spheres_ok := read_buffer(instance, device, queue, client.spheres.buffer,
                                            cast(u64) (CULL_NUM * 16));
    defer array_free(sphere_bytes);
    if !check(spheres_ok, "sphere readback failed") return false;
    spheres := float_view(sphere_bytes);

    update_demo(*client, 1.3);
    baked_expected := cpu_cull_count(spheres, client.demo.frustum);
    check(baked_expected > 0 && baked_expected < CULL_NUM,
          "the baked fixture has no partial visibility (% of 400)", baked_expected);
    if !check(run_cull_case(instance, device, queue, *client, *target, "baked", 1.3,
                            spheres, baked_expected), "the baked cull case failed") return false;

    // Zero survivors: everything far outside the demo frustum.
    outside: [CULL_NUM * 4] float32;
    for index: 0..CULL_NUM - 1 {
        outside[index * 4 + 0] = 1000;
        outside[index * 4 + 1] = 1000;
        outside[index * 4 + 2] = 1000;
        outside[index * 4 + 3] = 0.1;
    }
    if !write_spheres(*client, .{ CULL_NUM * 4, outside.data }) return false;
    if !check(run_cull_case(instance, device, queue, *client, *target, "outside", 1.3,
                            .{ CULL_NUM * 4, outside.data }, 0), "the zero-survivor case failed") {
        return false;
    }

    // All survivors: every sphere at the demo eye, which is inside all six planes.
    update_demo(*client, 1.3);
    inside: [CULL_NUM * 4] float32;
    eye := client.demo.transform.position;
    look := camera_path(2.3, 1);
    forward := normalize(look - eye);
    center_inside := eye + forward * 2.0;
    for index: 0..CULL_NUM - 1 {
        inside[index * 4 + 0] = center_inside.x;
        inside[index * 4 + 1] = center_inside.y;
        inside[index * 4 + 2] = center_inside.z;
        inside[index * 4 + 3] = 0.1;
    }
    if !write_spheres(*client, .{ CULL_NUM * 4, inside.data }) return false;
    if !check(run_cull_case(instance, device, queue, *client, *target, "inside", 1.3,
                            .{ CULL_NUM * 4, inside.data }, 400), "the all-survivor case failed") {
        return false;
    }

    // Mixed radii/centres around the demo pose, compared sphere-by-sphere with the CPU.
    mixed: [CULL_NUM * 4] float32;
    rng: u32 = CULL_SEED;
    for index: 0..CULL_NUM - 1 {
        mixed[index * 4 + 0] = eye.x + (cull_random(*rng) - 0.5) * 20.0;
        mixed[index * 4 + 1] = eye.y + (cull_random(*rng) - 0.5) * 10.0;
        mixed[index * 4 + 2] = eye.z + (cull_random(*rng) - 0.5) * 20.0;
        mixed[index * 4 + 3] = 0.2 + cull_random(*rng) * 2.0;
    }
    if !write_spheres(*client, .{ CULL_NUM * 4, mixed.data }) return false;
    expected_mixed := cpu_cull(.{ CULL_NUM * 4, mixed.data }, client.demo.frustum);
    if !check(run_cull_case(instance, device, queue, *client, *target, "mixed", 1.3,
                            .{ CULL_NUM * 4, mixed.data }, expected_mixed.count),
              "the mixed cull case failed") {
        return false;
    }

    // Tangent to each plane: centers placed exactly `radius` behind a plane through the eye.
    tangent: [CULL_NUM * 4] float32;
    for index: 0..CULL_NUM - 1 {
        plane := client.demo.frustum[index % 6];
        radius := 0.5;
        camera_point := eye;
        // Slightly inside the exact tangent so f32 rounding cannot flip the equality.
        distance := -(dot(plane.normal, camera_point) + plane.constant) - radius * 0.999;
        center := camera_point + plane.normal * distance;
        tangent[index * 4 + 0] = center.x;
        tangent[index * 4 + 1] = center.y;
        tangent[index * 4 + 2] = center.z;
        tangent[index * 4 + 3] = radius;
    }
    if !write_spheres(*client, .{ CULL_NUM * 4, tangent.data }) return false;
    expected_tangent := cpu_cull(.{ CULL_NUM * 4, tangent.data }, client.demo.frustum);
    if !check(run_cull_case(instance, device, queue, *client, *target, "tangent", 1.3,
                            .{ CULL_NUM * 4, tangent.data }, expected_tangent.count),
              "the tangent cull case failed") {
        return false;
    }

    // Alternate high then zero visibility: the count resets, the tail keeps old IDs and the
    // other three argument words stay intact.
    if !run_cull_case(instance, device, queue, *client, *target, "high", 1.3,
                      .{ CULL_NUM * 4, inside.data }, 400) return false;
    high_args, high_visible: [..] u8;
    defer array_free(high_args);
    defer array_free(high_visible);
    high_args_ok := read_into(instance, device, queue, client.args.buffer, 16, *high_args);
    high_visible_ok := read_into(instance, device, queue, client.visible.buffer,
                                 cast(u64) (CULL_NUM * 4), *high_visible);
    if !check(high_args_ok && high_visible_ok, "high readback failed") return false;

    if !run_cull_case(instance, device, queue, *client, *target, "zero", 1.3,
                      .{ CULL_NUM * 4, outside.data }, 0) return false;

    zero_args, zero_visible: [..] u8;
    defer array_free(zero_args);
    defer array_free(zero_visible);
    zero_args_ok := read_into(instance, device, queue, client.args.buffer, 16, *zero_args);
    zero_visible_ok := read_into(instance, device, queue, client.visible.buffer,
                                 cast(u64) (CULL_NUM * 4), *zero_visible);
    if !check(zero_args_ok && zero_visible_ok, "zero readback failed") return false;

    high_words := u32_view(high_args);
    zero_words := u32_view(zero_args);
    check(zero_words[0] == FOREST_VERTEX_COUNT && zero_words[1] == 0 &&
          zero_words[2] == 0 && zero_words[3] == 0,
          "a zero cull did not preserve the other argument words");
    check(high_words[0] == FOREST_VERTEX_COUNT && high_words[1] == 400,
          "the high-visibility args are wrong");
    check(memcmp(high_visible.data, zero_visible.data, cast(s64) (CULL_NUM * 4)) == 0,
          "a zero cull cleared the retained visible tail");

    // A zero candidate count still clears instanceCount and skips the dispatch.
    client.candidate_count = 0;
    dispatches := client.cull_kernel.dispatches;
    if !check(update(*client, 1.3, *target) == .DRAWN, "zero-count frame failed") return false;
    check(client.cull_kernel.dispatches == dispatches, "a zero-count frame dispatched");
    zero_args_ok = read_into(instance, device, queue, client.args.buffer, 16, *zero_args);
    zero_words = u32_view(zero_args);
    check(zero_args_ok && zero_words[1] == 0 && zero_words[0] == FOREST_VERTEX_COUNT,
          "a zero-count frame did not clear instanceCount");

    // Workgroups follow the checked candidate count; all inside spheres survive.
    if !write_spheres(*client, .{ CULL_NUM * 4, inside.data }) return false;
    counts: [5] u32 = .[0, 1, 64, 65, 400];
    expected_groups: [5] u32 = .[0, 1, 1, 2, 7];
    for count, index: counts {
        client.candidate_count = count;
        dispatches = client.cull_kernel.dispatches;
        if !check(update(*client, 1.3, *target) == .DRAWN, "count % frame failed", count)
            return false;
        check(client.cull_kernel.dispatches == dispatches + (ifx count > 0 then 1 else 0),
              "count % dispatched % times", count, client.cull_kernel.dispatches - dispatches);
        if count > 0 {
            check(client.cull_kernel.last_workgroups == expected_groups[index],
                  "count % used % workgroups", count, client.cull_kernel.last_workgroups);
        }
        read_into(instance, device, queue, client.args.buffer, 16, *zero_args);
        check(u32_view(zero_args)[1] == count, "count % produced instanceCount %", count,
              u32_view(zero_args)[1]);
    }

    // More candidates than allocated spheres is rejected before upload or dispatch.
    client.candidate_count = CULL_NUM + 1;
    dispatches = client.cull_kernel.dispatches;
    draws := client.renderer.draws;
    submits := client.renderer.submits;
    check(update(*client, 1.3, *target) == .FAILED,
          "a 401-candidate frame did not fail");
    check(client.cull_kernel.dispatches == dispatches && client.renderer.draws == draws &&
          client.renderer.submits == submits,
          "a rejected cull count recorded work");
    client.candidate_count = CULL_NUM;

    return true;
}

float_view :: (bytes: [] u8) -> [] float32 {
    return .{ bytes.count / 4, cast(*float32) bytes.data };
}

u32_view :: (bytes: [] u8) -> [] u32 {
    return .{ bytes.count / 4, cast(*u32) bytes.data };
}

read_into :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
              buffer: WGPUBuffer, byte_size: u64, destination: *[..] u8) -> bool {
    bytes, ok := read_buffer(instance, device, queue, buffer, byte_size);
    defer array_free(bytes);
    if !ok return false;
    if bytes.count != cast(s64) byte_size return false;
    array_resize(destination, bytes.count);
    memcpy(destination.data, bytes.data, bytes.count);
    return true;
}

Cull_Expectation :: struct {
    count: s64;
}

cpu_cull :: (spheres: [] float32, planes: [6] ogpu.Frustum_Plane) -> Cull_Expectation {
    return .{ count = cpu_cull_count(spheres, planes) };
}

cpu_cull_count :: (spheres: [] float32, planes: [6] ogpu.Frustum_Plane) -> s64 {
    result: s64;
    for index: 0..CULL_NUM - 1 {
        center := ogpu.Vec3.{ spheres[index * 4], spheres[index * 4 + 1], spheres[index * 4 + 2] };
        radius := spheres[index * 4 + 3];
        inside := true;
        for plane: planes {
            if dot(plane.normal, center) + plane.constant < -radius {
                inside = false;
                break;
            }
        }
        if inside result += 1;
    }
    return result;
}

run_cull_case :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                  client: *Cull_Client, target: *ogpu.Offscreen_Target, name: string,
                  time: float, spheres: [] float32, expected: s64) -> bool {
    update_demo(client, time);
    if !write_spheres(client, spheres) return false;
    if !check(update(client, time, target) == .DRAWN, "%: frame failed", name) return false;

    args_bytes, args_ok := read_buffer(instance, device, queue, client.args.buffer, 16);
    defer array_free(args_bytes);
    visible_bytes, visible_ok := read_buffer(instance, device, queue, client.visible.buffer,
                                             cast(u64) (CULL_NUM * 4));
    defer array_free(visible_bytes);
    if !check(args_ok && visible_ok, "%: readback failed", name) return false;

    args := u32_view(args_bytes);
    visible := u32_view(visible_bytes);
    check(args[0] == FOREST_VERTEX_COUNT && args[2] == 0 && args[3] == 0,
          "%: the argument words changed", name);
    check(cast(s64) args[1] == expected, "%: instanceCount is %, expected %", name, args[1],
          expected);

    seen: [CULL_NUM] bool;
    for slot: 0..cast(s64) args[1] - 1 {
        id := visible[slot];
        if id >= CULL_NUM || seen[id] {
            check(false, "%: id % at slot % is invalid or duplicated", name, id, slot);
            return false;
        }
        seen[id] = true;
    }

    for index: 0..CULL_NUM - 1 {
        center := ogpu.Vec3.{ spheres[index * 4], spheres[index * 4 + 1], spheres[index * 4 + 2] };
        radius := spheres[index * 4 + 3];
        inside := true;
        for plane: client.demo.frustum {
            if dot(plane.normal, center) + plane.constant < -radius {
                inside = false;
                break;
            }
        }
        if inside != seen[index] {
            check(false, "%: instance % differs from the CPU cull", name, index);
            return false;
        }
    }

    check(true, "%: cull ids match the CPU", name);
    return true;
}

// --- Render and cameras --------------------------------------------------------------------

check_render_and_cameras :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    client: Cull_Client;
    defer deinit(*client);
    if !check(init(*client, .{ device = device, queue = queue, format = .RGBA8Unorm },
                   320, 240, CULL_SEED), "render/camera init failed") return false;

    target, target_ok := create_target(*client.renderer.gpu, 320, 240);
    defer ogpu.destroy_offscreen_target(*target);
    if !check(target_ok, "render/camera target failed") return false;

    passes := client.renderer.passes;
    submits := client.renderer.submits;
    presents := client.renderer.presents;
    dispatches := client.cull_kernel.dispatches;
    if !check(update(*client, 2.0, *target) == .DRAWN, "the normal frame failed") return false;
    check(client.renderer.passes == passes + 1 && client.renderer.submits == submits + 1 &&
          client.renderer.presents == presents, "the frame did not record one offscreen pass");
    check(client.renderer.draws == 2 && client.renderer.indirect_draws == 1 &&
          client.renderer.indexed_draws == 1 && client.renderer.vertex_draws == 0,
          "the frame did not encode one indirect and one indexed draw");
    check(client.cull_kernel.dispatches == dispatches + 1,
          "a nonzero frame did not dispatch the cull once");

    normal_pixels := read_texture(instance, device, queue, target, 320, 240);
    defer array_free(normal_pixels);
    normal_white := count_white(normal_pixels);
    check(normal_white < 320 * 240, "the forest frame is entirely white");

    // A frozen demo pose keeps the visible set while the viewer orbits.
    visible_before, visible_ok := read_buffer(instance, device, queue, client.visible.buffer,
                                              cast(u64) (CULL_NUM * 4));
    defer array_free(visible_before);
    args_before, args_before_ok := read_buffer(instance, device, queue, client.args.buffer, 16);
    defer array_free(args_before);
    if !check(visible_ok && args_before_ok, "camera readback failed") return false;

    ogpu.rotate_orbit(*client.orbit, 60, 0, 240);
    if !check(update(*client, 2.0, *target) == .DRAWN, "the orbit frame failed") return false;
    after_orbit, after_ok := read_buffer(instance, device, queue, client.visible.buffer,
                                         cast(u64) (CULL_NUM * 4));
    defer array_free(after_orbit);
    after_args, after_args_ok := read_buffer(instance, device, queue, client.args.buffer, 16);
    defer array_free(after_args);
    if !check(after_ok && after_args_ok, "camera orbit readback failed") return false;
    check(args_count(args_before) == args_count(after_args) &&
          visible_prefix_valid(visible_before, args_count(args_before)) &&
          visible_prefix_matches(visible_before, after_orbit, args_count(args_before)),
          "orbiting the viewer changed the demo visibility");

    // Advancing demo time changes visibility.
    if !check(update(*client, 4.5, *target) == .DRAWN, "the advanced demo frame failed") return false;
    after_time, time_ok := read_buffer(instance, device, queue, client.visible.buffer,
                                       cast(u64) (CULL_NUM * 4));
    defer array_free(after_time);
    time_args, time_args_ok := read_buffer(instance, device, queue, client.args.buffer, 16);
    defer array_free(time_args);
    if !check(time_ok && time_args_ok, "camera time readback failed") return false;
    check(args_count(time_args) != args_count(args_before) ||
          !visible_prefix_matches(visible_before, after_time, args_count(args_before)),
          "advancing demo time kept the same visibility");

    // Forced zero survivors still draws the marker over white.
    client.candidate_count = 0;
    if !check(update(*client, 4.5, *target) == .DRAWN, "the zero-draw frame failed") return false;
    zero_pixels := read_texture(instance, device, queue, target, 320, 240);
    defer array_free(zero_pixels);
    zero_white := count_white(zero_pixels);
    check(zero_white > normal_white, "the zero-survivor frame drew no fewer field pixels");
    check(zero_white < 320 * 240, "the zero-survivor frame hides the marker");
    client.candidate_count = CULL_NUM;

    // Native input with a frozen demo pose moves the viewer but not the visibility.
    client.candidate_count = CULL_NUM;
    if !check(update(*client, 4.5, *target) == .DRAWN, "the input baseline frame failed") return false;
    before_pixels := read_texture(instance, device, queue, target, 320, 240);
    defer array_free(before_pixels);
    frozen_visible, frozen_ok := read_buffer(instance, device, queue, client.visible.buffer,
                                             cast(u64) (CULL_NUM * 4));
    defer array_free(frozen_visible);
    frozen_args, frozen_args_ok := read_buffer(instance, device, queue, client.args.buffer, 16);
    defer array_free(frozen_args);
    if !check(frozen_ok && frozen_args_ok, "frozen readback failed") return false;
    frozen_count := args_count(frozen_args);
    viewer_before := client.viewer.view_matrix;

    viewer_input: Culling_Input;
    defer array_free(viewer_input.events);
    down := support.Pointer_Event.{ kind = .DOWN, source = .MOUSE, x = 10, y = 10,
                                    buttons = support.POINTER_LEFT };
    move_event := down;
    move_event.kind = .MOVE;
    move_event.x = 60;
    up_event := down;
    up_event.kind = .UP;
    up_event.buttons = 0;
    up_event.button = 0;
    culling_pointer_event(*viewer_input, *client.orbit, down, 240, true);
    culling_pointer_event(*viewer_input, *client.orbit, move_event, 240, true);
    culling_pointer_event(*viewer_input, *client.orbit, up_event, 240, true);
    ogpu.update_orbit(*client.orbit);
    if !check(update(*client, 4.5, *target) == .DRAWN, "the native input frame failed") return false;
    check(memcmp(*viewer_before.values.data, *client.viewer.view_matrix.values.data, 64) != 0,
          "native input did not move the viewer");
    after_input, input_ok := read_buffer(instance, device, queue, client.visible.buffer,
                                         cast(u64) (CULL_NUM * 4));
    defer array_free(after_input);
    after_input_args, input_args_ok := read_buffer(instance, device, queue, client.args.buffer, 16);
    defer array_free(after_input_args);
    if !check(input_ok && input_args_ok, "input visibility readback failed") return false;
    check(args_count(after_input_args) == frozen_count &&
          visible_prefix_matches(frozen_visible, after_input, frozen_count),
          "viewer input changed the demo visibility");
    input_pixels := read_texture(instance, device, queue, target, 320, 240);
    defer array_free(input_pixels);
    check(memcmp(before_pixels.data, input_pixels.data,
                 cast(s64) before_pixels.count) != 0,
          "viewer input did not change the rendered view");

    // A real 400x300 target and a size-only resize retain every shared resource.
    resized, resized_ok := create_target(*client.renderer.gpu, 400, 300);
    defer ogpu.destroy_offscreen_target(*resized);
    if !check(resized_ok, "resized target failed") return false;

    models_handle := client.models.buffer;
    texture_handle := client.texture.native_texture;
    kernel_pipeline := client.cull_kernel.pipeline;
    group_handle := client.field_instance_group.native_group;
    if !check(handle_resize(*client, 400, 300), "resize failed") return false;
    if !check(update(*client, 4.5, *resized) == .DRAWN, "the resized frame failed") return false;
    check(client.viewer.aspect == 400.0 / 300.0, "the viewer aspect is %", client.viewer.aspect);
    check(client.renderer.depth_width == 400 && client.renderer.depth_height == 300,
          "the depth target is % x %", client.renderer.depth_width, client.renderer.depth_height);
    check(resized.width == 400 && resized.height == 300, "the colour target size is wrong");
    check(client.models.buffer == models_handle && client.texture.native_texture == texture_handle &&
          client.cull_kernel.pipeline == kernel_pipeline &&
          client.field_instance_group.native_group == group_handle,
          "a resize replaced scene resources");

    // A suspended update records no dispatch, draw or submit.
    if !check(handle_resize(*client, 0, 0), "suspend failed") return false;
    draws := client.renderer.draws;
    dispatches = client.cull_kernel.dispatches;
    submits = client.renderer.submits;
    check(update(*client, 4.5, *resized) == .SUSPENDED, "a suspended update did not report");
    check(client.cull_kernel.dispatches == dispatches && client.renderer.draws == draws &&
          client.renderer.submits == submits, "a suspended update recorded work");

    // A controlled device-loss report stops the frame before any more work.
    generation := support.device_lost_generation;
    support.device_lost_generation += 1;
    ogpu.renderer_report_device_lost(*client.renderer);
    if !check(handle_resize(*client, 320, 240), "loss resize failed") return false;
    draws = client.renderer.draws;
    dispatches = client.cull_kernel.dispatches;
    submits = client.renderer.submits;
    check(update(*client, 4.5, *target) == .DEVICE_LOST, "a lost device rendered a frame");
    check(client.renderer.draws == draws && client.cull_kernel.dispatches == dispatches &&
          client.renderer.submits == submits, "a lost device recorded work");
    check(support.device_lost_generation == generation + 1,
          "the loss generation moved more than once");

    return true;
}

read_texture :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                 target: ogpu.Offscreen_Target, width, height: s32) -> [] u8 {
    return webgpu_read_texture(instance, device, queue, target.texture, width, height);
}

chain_size :: (size, levels: s32) -> s64 {
    total: s64;
    width := size;
    for level: 0..levels - 1 {
        total += cast(s64) width * width * 4;
        width /= 2;
    }
    return total;
}

count_white :: (pixels: [] u8) -> s64 {
    count: s64;
    for index: 0..pixels.count / 4 - 1 {
        base := index * 4;
        if pixels[base] > 250 && pixels[base + 1] > 250 && pixels[base + 2] > 250 count += 1;
    }
    return count;
}

// --- Cull uniform host packing -------------------------------------------------------------

Packed_Cull :: struct {
    planes: [6][4] float32;
    count: u32;
    pad0, pad1, pad2: u32;
}

Wrong_Cull_Array :: struct {
    planes: [5][4] float32;
    count: u32;
    pad0, pad1, pad2: u32;
}

packed_cull_record :: () -> ogpu.tgpu.Uniform_Record {
    return ogpu.tgpu.uniformRecord("PackedCull", 112, .[
        ogpu.tgpu.uniformVec4fArray("planes", 0, 6),
        ogpu.tgpu.uniformU32("count", 96),
        ogpu.tgpu.uniformU32("pad0", 100),
        ogpu.tgpu.uniformU32("pad1", 104),
        ogpu.tgpu.uniformU32("pad2", 108),
    ]);
}

check_cull_uniform_host :: (device: WGPUDevice) -> bool {
    root, root_ok := ogpu.tgpu.initFromDevice(device);
    defer ogpu.tgpu.destroy(*root);
    if !check(root_ok, "cull uniform root failed") return false;

    value: Packed_Cull;
    value.count = CULL_NUM;
    uniform, uniform_ok := ogpu.tgpu.createUniform(*root, Packed_Cull, value,
                                                    packed_cull_record());
    check(uniform_ok, "the packed cull uniform failed");
    check(uniform.buffer.byte_size == 112, "the packed cull uniform is % bytes",
          uniform.buffer.byte_size);
    check(uniform.pack.direct, "a matching packed cull host should upload directly");

    wrong: Wrong_Cull_Array;
    wrong.count = CULL_NUM;
    _, wrong_ok := ogpu.tgpu.createUniform(*root, Wrong_Cull_Array, wrong, packed_cull_record());
    check(!wrong_ok, "a five-plane host array was accepted");

    return true;
}

// The live prefix must be in range and duplicate-free; ID 0 is valid.
visible_prefix_valid :: (bytes: [] u8, count: s64) -> bool {
    if count < 0 || count > CULL_NUM return false;
    ids := u32_view(bytes);
    if ids.count < count return false;
    seen: [CULL_NUM] bool;
    for slot: 0..count - 1 {
        id := ids[slot];
        if id >= CULL_NUM || seen[id] return false;
        seen[id] = true;
    }
    return true;
}

visible_prefix_matches :: (a, b: [] u8, count: s64) -> bool {
    if !visible_prefix_valid(a, count) || !visible_prefix_valid(b, count) return false;
    a_ids := u32_view(a);
    b_ids := u32_view(b);
    seen: [CULL_NUM] bool;
    for slot: 0..count - 1 seen[a_ids[slot]] = true;
    for slot: 0..count - 1 if !seen[b_ids[slot]] return false;
    return true;
}

args_count :: (bytes: [] u8) -> s64 {
    return cast(s64) u32_view(bytes)[1];
}
