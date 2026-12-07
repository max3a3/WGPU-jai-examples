// Headless picking-cabinet checks: source geometry/hierarchy/IDs, the production five-cabinet
// renderer, picks, selection and occlusion, edge shape, the reference gesture model, resize and
// lifetime, the frame contract and partial cleanup.
//
// Build with:
//   jaic -import_dir modules examples/picking-cabinet/smoke.jai -exe picking_cabinet_smoke
#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "Math";
#import "Extensions/WebGPU";
support :: #import "Example_Support";
tgpu :: #import "T_WGPU";
#load "scene.jai";
#load "render.jai";
#load "input.jai";

SMOKE_FORMAT :: WGPUTextureFormat.RGBA8Unorm;

SMOKE_WIDTH :: 320;
SMOKE_HEIGHT :: 200;

SMOKE_ORANGE :: s32.[255, 128, 0];

Smoke_Fixture :: struct {
    scene: Cabinet_Scene;
    pair: s32;
    blocker: s32;
    far: s32;
    pair_left_id: u32;
    pair_right_id: u32;
    blocker_id: u32;
    far_id: u32;
}

main :: () {
    result := smoke_main();
    report := make_leak_report();
    count, bytes: s64;
    for summary: report.sorted_summaries {
        count += summary.count;
        bytes += summary.bytes;
    }
    if count != 0 {
        log_leak_report(report);
        if result == 0 result = 1;
    }
    print("picking cabinet smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);
    if result != 0 exit(result);
}

smoke_main :: () -> s32 {
    args := get_command_line_arguments();
    defer free(args.data);

    if args.count != 1 {
        print("usage: picking_cabinet_smoke\n");
        return 2;
    }

    return ifx run_smoke() then cast(s32) 0 else 1;
}

run_smoke :: () -> bool {
    checks, failures: s64;

    smoke_cpu_checks(*checks, *failures);
    smoke_gesture_checks(*checks, *failures);
    smoke_camera_checks(*checks, *failures);

    instance := wgpuCreateInstance(null);
    if !instance {
        log_error("picking cabinet smoke: could not create a WebGPU instance");
        return false;
    }
    defer wgpuInstanceRelease(instance);

    adapter := webgpu_request_adapter(instance);
    if !adapter {
        log_error("picking cabinet smoke: no GPU adapter");
        return false;
    }
    defer wgpuAdapterRelease(adapter);

    device := support.request_device(instance, adapter);
    if !device {
        log_error("picking cabinet smoke: could not create a device");
        return false;
    }
    defer wgpuDeviceRelease(device);

    root, root_ok := tgpu.initFromDevice(device);
    if !root_ok return false;
    defer tgpu.destroy(*root);

    wgpuDevicePushErrorScope(device, .Validation);

    fixture := smoke_fixture();
    renderer, renderer_ok := cabinet_create_renderer(*root, fixture.scene, SMOKE_FORMAT);

    colour: tgpu.Texture;
    colour_ok := false;

    if renderer_ok {
        colour, colour_ok = tgpu.createTexture(*root, .{
            width = SMOKE_WIDTH, height = SMOKE_HEIGHT, format = SMOKE_FORMAT,
            usage = .RenderAttachment | .CopySrc, label = "picking cabinet smoke colour",
        });
    }

    error_type, message := webgpu_pop_error_scope(instance, device);

    check(*checks, *failures, renderer_ok && colour_ok && error_type == .NoError,
          "scene, renderer and targets failed: % %", error_type, message);

    if !renderer_ok || !colour_ok || error_type != .NoError {
        print("picking cabinet smoke: % checks, % failed\n", checks, failures);
        return false;
    }

    staging_desc: WGPUBufferDescriptor;
    staging_desc.size = 256;
    staging_desc.usage = .MapRead | .CopyDst;
    staging := wgpuDeviceCreateBuffer(device, *staging_desc);

    if !staging {
        log_error("picking cabinet smoke: could not create the pick staging buffer");
        return false;
    }

    pick_state := Cabinet_Pick_State.{};
    pick_state.buffer = staging;
    renderer.pick = *pick_state;

    defer {
        cabinet_complete_pending_pick(instance, *renderer);
        if pick_state.buffer wgpuBufferRelease(pick_state.buffer);
        cabinet_release_renderer(*renderer);
        tgpu.release(*colour);
    }

    if !cabinet_write_objects(*root, *renderer, fixture.scene) return false;

    aspect := cast(float) SMOKE_WIDTH / cast(float) SMOKE_HEIGHT;
    camera := smoke_fixture_camera(aspect);

    if !cabinet_recreate_targets(*root, *renderer, SMOKE_WIDTH, SMOKE_HEIGHT) return false;
    if !smoke_write_camera(*root, *renderer, camera) return false;

    smoke_frame_contract(instance, device, *root, *renderer, fixture.scene, colour, *checks, *failures);
    smoke_pick_checks(instance, device, *root, *renderer, fixture, colour, camera, *checks, *failures);
    smoke_selection_checks(instance, device, *root, *renderer, fixture, colour, camera, *checks, *failures);
    smoke_edge_checks(instance, device, *root, *renderer, fixture, colour, camera, *checks, *failures);
    smoke_resize_checks(instance, device, *root, *renderer, fixture, colour, camera, *checks, *failures);
    smoke_production_checks(instance, device, *root, renderer.pick, *checks, *failures);
    smoke_cleanup_checks(instance, *root, *renderer, fixture.scene, colour, *checks, *failures);

    print("picking cabinet smoke: % checks, % failed\n", checks, failures);

    return failures == 0;
}

smoke_write_camera :: (root: *tgpu.Root, renderer: *Cabinet_Renderer,
                       camera: support.Orbit_Camera) -> bool {
    return cabinet_write_camera(root, renderer,
                                multiply(camera.projection, support.orbit_view(camera)));
}

smoke_draw :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
               renderer: *Cabinet_Renderer, scene: Cabinet_Scene, colour: tgpu.Texture,
               pick: *Cabinet_Pick_Request) -> [] u8 {
    if !cabinet_record_frame(root, renderer, scene, colour.native_view, pick) {
        log_error("picking cabinet smoke: draw failed");
        return .[];
    }

    wgpuInstanceProcessEvents(instance);

    return webgpu_read_texture(instance, device, root.queue, colour.native_texture,
                               colour.width, colour.height);
}

smoke_wait_pick :: (instance: WGPUInstance, renderer: *Cabinet_Renderer) -> bool {
    for 0..2000 {
        wgpuInstanceProcessEvents(instance);
        if renderer.pick.done return true;
        sleep_milliseconds(1);
    }

    return false;
}

smoke_pick :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
               renderer: *Cabinet_Renderer, scene: Cabinet_Scene, colour: tgpu.Texture,
               x, y: u32, token, generation: u64) -> id: u32, ok: bool {
    request := Cabinet_Pick_Request.{ token = token, generation = generation, x = x, y = y };
    frame := smoke_draw(instance, device, root, renderer, scene, colour, *request);
    defer array_free(frame);

    if !smoke_wait_pick(instance, renderer) return 0, false;

    finished, read_ok := cabinet_finish_pick(renderer, *id);

    return id, finished && read_ok;
}

smoke_project :: (camera: support.Orbit_Camera, world: Vector3,
                  width, height: s32) -> [2] s64 {
    view_projection := multiply(camera.projection, support.orbit_view(camera));
    clip := view_projection * xyzw(world.x, world.y, world.z, 1.0);
    ndc_x := clip.x / clip.w;
    ndc_y := clip.y / clip.w;
    x := cast(s64) ((ndc_x * 0.5 + 0.5) * cast(float) width);
    y := cast(s64) ((0.5 - ndc_y * 0.5) * cast(float) height);

    if x < 0 x = 0;
    if x > width - 1 x = width - 1;
    if y < 0 y = 0;
    if y > height - 1 y = height - 1;

    return .[x, y];
}

smoke_fixture_camera :: (aspect: float) -> support.Orbit_Camera {
    settings := cabinet_orbit_settings();
    return support.orbit_start(xyz(0, 0.7, 10), xyz(0, 0, 0), aspect, settings);
}

smoke_fixture :: () -> Smoke_Fixture {
    fixture: Smoke_Fixture;
    cabinet_fill_cube_geometry(*fixture.scene.vertices);

    root := cabinet_add_node(*fixture.scene, -1, "root", false);
    fixture.pair = cabinet_add_node(*fixture.scene, root, "pair", true);

    cabinet_add_mesh(*fixture.scene, fixture.pair, "pair-left",
                     cabinet_trs(xyz(-1.5, 0, 0), 0, xyz(1.4, 1.4, 1.4)),
                     cabinet_tint(200, 120, 80));
    cabinet_add_mesh(*fixture.scene, fixture.pair, "pair-right",
                     cabinet_trs(xyz(0.5, 0, 0), 0, xyz(1.4, 1.4, 1.4)),
                     cabinet_tint(210, 130, 90));
    fixture.blocker = cabinet_add_mesh(*fixture.scene, root, "blocker",
                     cabinet_trs(xyz(0.9, 0, 2), 0, xyz(1.0, 1.0, 1.0)),
                     cabinet_tint(80, 160, 200), true);
    fixture.far = cabinet_add_mesh(*fixture.scene, root, "far",
                     cabinet_trs(xyz(-4, 0, -4), 0, xyz(8, 8, 8)),
                     cabinet_tint(120, 200, 120), true);

    fixture.pair_left_id = 1;
    fixture.pair_right_id = 2;
    fixture.blocker_id = 3;
    fixture.far_id = 4;

    cabinet_update_world(*fixture.scene);
    return fixture;
}

#scope_module

check :: (checks: *s64, failures: *s64, ok: bool, message: string, args: ..Any) {
    checks.* += 1;

    if ok return;

    failures.* += 1;
    print("FAIL: %\n", tprint(message, ..args));
}

pixel_at :: (pixels: [] u8, width, x, y: s64) -> [4] s32 {
    base := (y * width + x) * 4;

    return .[cast(s32) pixels[base], cast(s32) pixels[base + 1], cast(s32) pixels[base + 2],
             cast(s32) pixels[base + 3]];
}

near_value :: (value, expected, tolerance: s64) -> bool {
    return abs(value - expected) <= tolerance;
}

pixel_matches :: (pixel: [4] s32, rgb: [3] s32, tolerance: s32) -> bool {
    return near_value(pixel[0], rgb[0], tolerance) && near_value(pixel[1], rgb[1], tolerance) &&
           near_value(pixel[2], rgb[2], tolerance) && near_value(pixel[3], 255, tolerance);
}

pixels_equal :: (a, b: [4] s32) -> bool {
    return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
}

has_colour_near :: (pixels: [] u8, width, height, centre_x, centre_y, radius: s64,
                    rgb: [3] s32, tolerance: s32) -> bool {
    for y: centre_y - radius..centre_y + radius {
        if y < 0 || y >= height continue;

        for x: centre_x - radius..centre_x + radius {
            if x < 0 || x >= width continue;
            if pixel_matches(pixel_at(pixels, width, x, y), rgb, tolerance) return true;
        }
    }

    return false;
}

smoke_cpu_checks :: (checks: *s64, failures: *s64) {
    check(checks, failures, size_of(Cabinet_Vertex) == 16, "the vertex record is % bytes, not 16",
          size_of(Cabinet_Vertex));

    info := cast(*Type_Info_Struct) type_info(Cabinet_Vertex);
    check(checks, failures, info.members[0].offset_in_bytes == 0 && info.members[1].offset_in_bytes == 12,
          "the vertex record is not position at 0 and colour at 12");

    object_info := cast(*Type_Info_Struct) type_info(Cabinet_Object_Uniform);
    check(checks, failures, object_info.runtime_size == 96 &&
                           object_info.members[0].offset_in_bytes == 0 &&
                           object_info.members[1].offset_in_bytes == 64 &&
                           object_info.members[2].offset_in_bytes == 80,
          "the object uniform is not world at 0, colour at 64 and ID at 80 in 96 bytes");

    scene := cabinet_source_scene();
    check(checks, failures, scene.node_count == 72 && scene.mesh_count == 45,
          "the source scene has % nodes and % meshes, expected 72 and 45", scene.node_count,
          scene.mesh_count);

    check(checks, failures, scene.nodes[0].name == "root" && scene.nodes[0].parent == -1 &&
                           scene.nodes[1].name == "cabinets" && scene.nodes[1].parent == 0 &&
                           scene.nodes[2].name == "cabinet0" && scene.nodes[2].parent == 1 &&
                           scene.nodes[3].name == "cabinet0-mesh" && scene.nodes[3].parent == 2 &&
                           scene.nodes[4].name == "drawer0" && scene.nodes[4].parent == 2,
          "the source node order or parents differ");

    body_ids: [5] u32 = .[1, 10, 19, 28, 37];
    for index: 0..4 {
        check(checks, failures, scene.meshes[body_ids[index] - 1].node >= 0 &&
                               scene.nodes[scene.meshes[body_ids[index] - 1].node].name ==
                               CABINET_BODY_NAMES[index],
              "body % is not at ID %", index, body_ids[index]);
    }

    check(checks, failures, scene.meshes[43].node >= 0 &&
                           scene.nodes[scene.meshes[43].node].name == "drawer3-drawer-mesh" &&
                           scene.nodes[scene.meshes[44].node].name == "drawer3-handle-mesh",
          "the last drawer/handle are not IDs 44 and 45");

    check(checks, failures, abs(scene.meshes[0].tint[0] - 0.75) < 0.0001 &&
                           scene.meshes[0].tint[3] == 1.0 &&
                           abs(scene.meshes[2].tint[0] - 0.5) < 0.0001,
          "the body is not opaque or the handle tint changed");

    // The source cube: eight positions, the index runs and the six colour triplets.
    expected_positions: [36][3] float32 = .[
        .[0, 0, 0], .[0, 1, 0], .[0, 0, -1], .[0, 1, 0], .[0, 1, -1], .[0, 0, -1],
        .[1, 0, 0], .[1, 0, -1], .[1, 1, 0], .[1, 1, 0], .[1, 0, -1], .[1, 1, -1],
        .[0, 0, 0], .[1, 0, 0], .[0, 1, 0], .[0, 1, 0], .[1, 0, 0], .[1, 1, 0],
        .[0, 0, -1], .[0, 1, -1], .[1, 0, -1], .[1, 0, -1], .[0, 1, -1], .[1, 1, -1],
        .[0, 0, 0], .[0, 0, -1], .[1, 0, 0], .[1, 0, 0], .[0, 0, -1], .[1, 0, -1],
        .[0, 1, 0], .[1, 1, 0], .[0, 1, -1], .[0, 1, -1], .[1, 1, 0], .[1, 1, -1],
    ];
    expected_colors: [6][3] u8 = .[
        .[200, 70, 120], .[80, 70, 200], .[70, 200, 210],
        .[160, 160, 220], .[90, 130, 110], .[200, 200, 70],
    ];

    bad_vertices: s64;
    for index: 0..35 {
        vertex := scene.vertices[index];
        expected := expected_positions[index];
        color := expected_colors[index / 6];

        if vertex.position[0] != expected[0] || vertex.position[1] != expected[1] ||
           vertex.position[2] != expected[2] || vertex.color[0] != color[0] ||
           vertex.color[1] != color[1] || vertex.color[2] != color[2] ||
           vertex.color[3] != 255 bad_vertices += 1;
    }

    check(checks, failures, bad_vertices == 0, "% cube vertices differ from the source", bad_vertices);

    // Selection: a body selects its nine descendants; a drawer selects its two meshes.
    cabinet_apply_pick(*scene, 1);
    check(checks, failures, scene.selected_node == 2 && scene.selected_count == 9,
          "the cabinet0 body selected % meshes", scene.selected_count);

    neighbors: s64;
    for index: 0..scene.selected_count - 1 {
        if scene.selected_meshes[index] > 8 neighbors += 1;
    }

    check(checks, failures, neighbors == 0, "the cabinet0 body included % neighbour meshes", neighbors);

    cabinet_apply_pick(*scene, 2);
    check(checks, failures, scene.selected_count == 2, "the drawer0 mesh selected % meshes", scene.selected_count);

    cabinet_apply_pick(*scene, 45);
    check(checks, failures, scene.selected_count == 2 &&
                           scene.nodes[scene.selected_node].name == "drawer3",
          "the last handle did not select its drawer");

    // Bounds use the source cube's [0, 0, -1]..[1, 1, 0] corners.
    cabinet_apply_pick(*scene, 1);
    min_corner, max_corner, found := cabinet_selected_bounds(scene);

    check(checks, failures, found &&
                           near_value(cast(s64) (min_corner.x * 1000), 0, 1) &&
                           near_value(cast(s64) (min_corner.z * 1000), -54000, 1) &&
                           near_value(cast(s64) (max_corner.x * 1000), 46000, 1) &&
                           near_value(cast(s64) (max_corner.y * 1000), 138_000, 1),
          "the cabinet0 bounds are (%, %, %) to (%, %, %)", min_corner.x, min_corner.y,
          min_corner.z, max_corner.x, max_corner.y, max_corner.z);
}

smoke_camera_checks :: (checks: *s64, failures: *s64) {
    camera := cabinet_orbit_camera(1);
    eye := support.orbit_eye(camera);
    check(checks, failures, near_value(cast(s64) (camera.pitch * 1000), cast(s64) (0.2 * PI * 1000), 1) &&
                           camera.radius == CABINET_INITIAL_RADIUS && camera.target.y == 80,
          "the shared orbit camera did not preserve the initial cabinet view");
    check(checks, failures, near_value(cast(s64) (eye.y * 1000), cast(s64) ((80 + 300.0 * sin(0.2 * PI)) * 1000), 2),
          "the shared orbit eye has the wrong elevation");
}

smoke_gesture_checks :: (checks: *s64, failures: *s64) {
    camera := cabinet_orbit_camera(1);
    original_radius := camera.radius;
    support.orbit_drag(*camera, 40, -20);
    check(checks, failures, camera.yaw != 0 && camera.pitch > 0,
          "the shared orbit camera did not apply drag deltas");

    support.orbit_zoom(*camera, 25);
    check(checks, failures, camera.radius == original_radius + 25,
          "the shared orbit camera did not apply zoom");

    support.orbit_set_aspect(*camera, 0.5);
    check(checks, failures, camera.aspect == 0.5 && camera.projection_valid,
          "the shared orbit camera did not refresh its projection");

    view := support.orbit_view(camera);
    pan_scale := camera.radius * 0.001;
    target_before := camera.target;
    support.camera_translate(*camera, 10, 0);
    delta := camera.target - target_before;
    in_view := view * Vector4.{ delta.x, delta.y, delta.z, 0 };
    check(checks, failures, abs(in_view.x + 10 * pan_scale) < 0.0001 &&
          abs(in_view.y) < 0.0001 && abs(in_view.z) < 0.0001,
          "camera translation did not follow the shared camera's right axis");

    target_before = camera.target;
    support.camera_translate(*camera, 0, 10);
    delta = camera.target - target_before;
    in_view = view * Vector4.{ delta.x, delta.y, delta.z, 0 };
    check(checks, failures, abs(in_view.x) < 0.0001 &&
          abs(in_view.y - 10 * pan_scale) < 0.0001 && abs(in_view.z) < 0.0001,
          "camera translation did not follow the shared camera's up axis");

    x, y, valid := cabinet_pick_pixel(319, 199, 320, 200, 640, 400);
    check(checks, failures, valid && x == 638 && y == 398,
          "the last client pixel mapped to the wrong drawable pixel");
}

smoke_frame_contract :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                        renderer: *Cabinet_Renderer, scene: Cabinet_Scene, colour: tgpu.Texture,
                        checks: *s64, failures: *s64) {
    submits := renderer.submits;
    maps := renderer.maps;
    presents := renderer.presents;

    frame := smoke_draw(instance, device, root, renderer, scene, colour, null);
    defer array_free(frame);

    check(checks, failures, renderer.submits == submits + 1 && renderer.maps == maps &&
                           renderer.presents == presents && renderer.presents == 0,
          "a plain frame did not submit once without mapping or presenting");

    request := Cabinet_Pick_Request.{ token = 1, generation = 0, x = 10, y = 10 };
    picked := smoke_draw(instance, device, root, renderer, scene, colour, *request);
    defer array_free(picked);

    check(checks, failures, renderer.submits == submits + 2 && renderer.maps == maps + 1,
          "a pick frame did not submit once and start one map");

    if !smoke_wait_pick(instance, renderer) return;

    id: u32;
    cabinet_finish_pick(renderer, *id);
}

smoke_pick_checks :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                      renderer: *Cabinet_Renderer, fixture: Smoke_Fixture, colour: tgpu.Texture,
                      camera: support.Orbit_Camera, checks: *s64, failures: *s64) {
    left := smoke_project(camera, xyz(-0.8, 0.7, 0), SMOKE_WIDTH, SMOKE_HEIGHT);
    right := smoke_project(camera, xyz(0.7, 0.7, 0), SMOKE_WIDTH, SMOKE_HEIGHT);
    blocker := smoke_project(camera, xyz(1.4, 0.5, 3), SMOKE_WIDTH, SMOKE_HEIGHT);

    id, ok := smoke_pick(instance, device, root, renderer, fixture.scene, colour,
                         cast(u32) left[0], cast(u32) left[1], 1, 0);
    check(checks, failures, ok && id == fixture.pair_left_id,
          "the foreground pick returned % (ok %), expected %", id, ok, fixture.pair_left_id);
    check(checks, failures, id != fixture.far_id, "the farther box won the foreground pick");

    id, ok = smoke_pick(instance, device, root, renderer, fixture.scene, colour,
                        cast(u32) right[0], cast(u32) right[1], 1, 0);
    check(checks, failures, ok && id == fixture.pair_right_id,
          "the second visible child returned % (ok %), expected %", id, ok, fixture.pair_right_id);

    id, ok = smoke_pick(instance, device, root, renderer, fixture.scene, colour,
                        cast(u32) blocker[0], cast(u32) blocker[1], 1, 0);
    check(checks, failures, ok && id == fixture.blocker_id,
          "the nearer blocker returned % (ok %), expected %", id, ok, fixture.blocker_id);

    id, ok = smoke_pick(instance, device, root, renderer, fixture.scene, colour, 0, 0, 1, 0);
    check(checks, failures, ok && id == 0, "a clear pixel returned %, not 0", id);

    value := cabinet_object_value(fixture.scene, cast(s32) fixture.blocker_id - 1);
    value.id = 300;
    if !tgpu.write(root, renderer.objects[fixture.blocker_id - 1].uniform, value) {
        check(checks, failures, false, "could not write the high ID uniform");
        return;
    }

    id, ok = smoke_pick(instance, device, root, renderer, fixture.scene, colour,
                        cast(u32) blocker[0], cast(u32) blocker[1], 1, 0);
    check(checks, failures, ok && id == 300, "the unsigned pick returned %, not 300", id);

    value.id = fixture.blocker_id;
    tgpu.write(root, renderer.objects[fixture.blocker_id - 1].uniform, value);
}

smoke_selection_checks :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                           renderer: *Cabinet_Renderer, fixture: Smoke_Fixture, colour: tgpu.Texture,
                           camera: support.Orbit_Camera, checks: *s64, failures: *s64) {
    scene := fixture.scene;

    baseline := smoke_draw(instance, device, root, renderer, scene, colour, null);
    defer array_free(baseline);

    if baseline.count != SMOKE_WIDTH * SMOKE_HEIGHT * 4 return;

    check(checks, failures, cabinet_apply_pick(*scene, fixture.pair_left_id) &&
                           scene.selected_node == fixture.pair && scene.selected_count == 2,
          "clicking a child did not select its logical parent with both descendants");

    selects_before := renderer.submits;
    maps_before := renderer.maps;

    selected := smoke_draw(instance, device, root, renderer, scene, colour, null);
    defer array_free(selected);

    check(checks, failures, renderer.submits == selects_before + 1 && renderer.maps == maps_before,
          "a selected frame did not submit once without mapping");

    if selected.count != baseline.count return;

    left := smoke_project(camera, xyz(-0.8, 0.7, 0), SMOKE_WIDTH, SMOKE_HEIGHT);
    right_visible := smoke_project(camera, xyz(0.7, 0.7, 0), SMOKE_WIDTH, SMOKE_HEIGHT);
    hidden := smoke_project(camera, xyz(1.4, 0.5, 0), SMOKE_WIDTH, SMOKE_HEIGHT);

    check(checks, failures, pixels_equal(pixel_at(selected, SMOKE_WIDTH, left[0], left[1]),
                                         pixel_at(baseline, SMOKE_WIDTH, left[0], left[1])),
          "the selected interior did not preserve the scene colour");
    check(checks, failures, pixels_equal(pixel_at(selected, SMOKE_WIDTH, right_visible[0], right_visible[1]),
                                         pixel_at(baseline, SMOKE_WIDTH, right_visible[0], right_visible[1])),
          "the second visible descendant was not preserved");
    check(checks, failures, pixels_equal(pixel_at(selected, SMOKE_WIDTH, hidden[0], hidden[1]),
                                         pixel_at(baseline, SMOKE_WIDTH, hidden[0], hidden[1])),
          "the selected geometry hidden behind the blocker contributed a mask");

    check(checks, failures, cabinet_apply_pick(*scene, 0) && scene.selected_count == 0,
          "a background pick did not clear the selection");

    cleared := smoke_draw(instance, device, root, renderer, scene, colour, null);
    defer array_free(cleared);

    if cleared.count != baseline.count return;

    check(checks, failures, pixels_equal(pixel_at(cleared, SMOKE_WIDTH, left[0], left[1]),
                                         pixel_at(baseline, SMOKE_WIDTH, left[0], left[1])),
          "the cleared frame did not match the unselected baseline");

    cabinet_apply_pick(*scene, fixture.pair_left_id);
    check(checks, failures, cabinet_apply_pick(*scene, 999) && scene.selected_count == 0,
          "an invalid ID did not clear the selection");
}

smoke_edge_checks :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                      renderer: *Cabinet_Renderer, fixture: Smoke_Fixture, colour: tgpu.Texture,
                      camera: support.Orbit_Camera, checks: *s64, failures: *s64) {
    scene := fixture.scene;
    cabinet_apply_pick(*scene, fixture.pair_left_id);

    selected := smoke_draw(instance, device, root, renderer, scene, colour, null);
    defer array_free(selected);

    if selected.count != SMOKE_WIDTH * SMOKE_HEIGHT * 4 return;

    edge := smoke_project(camera, xyz(-1.5, 0.7, 0), SMOKE_WIDTH, SMOKE_HEIGHT);
    outside_x := edge[0] - 2;

    check(checks, failures, has_colour_near(selected, SMOKE_WIDTH, SMOKE_HEIGHT, outside_x,
                                            edge[1], 1, SMOKE_ORANGE, 4),
          "no orange outline within two pixels outside the silhouette at %", edge);

    far_x := edge[0] - 8;

    if far_x >= 0 {
        check(checks, failures, !has_colour_near(selected, SMOKE_WIDTH, SMOKE_HEIGHT, far_x,
                                                 edge[1], 0, SMOKE_ORANGE, 4),
              "the outline reached beyond the two-pixel neighbourhood");
    }

    far_node := scene.meshes[fixture.far_id - 1].node;
    scene.local[far_node] = cabinet_trs(xyz(0, 0, -10), 0, xyz(60, 40, 10));
    cabinet_update_world(*scene);
    if !cabinet_write_objects(root, renderer, scene) {
        check(checks, failures, false, "could not write the edge fixture");
        return;
    }

    cabinet_select_node(*scene, far_node);

    edge_frame := smoke_draw(instance, device, root, renderer, scene, colour, null);
    defer array_free(edge_frame);

    check(checks, failures, edge_frame.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4,
          "the framebuffer-edge silhouette did not render");

    if edge_frame.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4 {
        probe := pixel_at(edge_frame, SMOKE_WIDTH, 1, SMOKE_HEIGHT / 2);
        check(checks, failures, !pixel_matches(probe, SMOKE_ORANGE, 4),
              "the mask interior at the framebuffer edge turned orange");
    }

    scene.local[far_node] = cabinet_trs(xyz(-4, 0, -4), 0, xyz(8, 8, 8));
    cabinet_update_world(*scene);
    cabinet_write_objects(root, renderer, scene);
    cabinet_select_node(*scene, -1);
}

smoke_resize_checks :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                        renderer: *Cabinet_Renderer, fixture: Smoke_Fixture, colour: tgpu.Texture,
                        camera: support.Orbit_Camera, checks: *s64, failures: *s64) {
    group_record := renderer.objects[0].group.group_record;
    uniform_record := renderer.objects[0].uniform.buffer.record;
    vertex_record := renderer.vertex_buffer.record;

    cabinet_apply_pick(*fixture.scene, fixture.pair_left_id);

    #if tgpu.LEDGER_DEBUG {
        stable := tgpu.rootLiveCount(root);
    }

    frame := smoke_draw(instance, device, root, renderer, fixture.scene, colour, null);
    defer array_free(frame);

    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root) == stable,
              "a repeated frame changed the live record count from % to %", stable,
              tgpu.rootLiveCount(root));
    }

    if !cabinet_recreate_targets(root, renderer, 200, 320) {
        check(checks, failures, false, "could not recreate tall targets");
        return;
    }

    check(checks, failures, renderer.objects[0].group.group_record == group_record &&
                           renderer.objects[0].uniform.buffer.record == uniform_record &&
                           renderer.vertex_buffer.record == vertex_record,
          "resizing changed a mesh group, uniform or vertex buffer record");

    support.orbit_set_aspect(*camera, 200.0 / 320.0);
    smoke_write_camera(root, renderer, *camera);

    tall_colour, tall_ok := tgpu.createTexture(root, .{
        width = 200, height = 320, format = SMOKE_FORMAT,
        usage = .RenderAttachment | .CopySrc, label = "picking cabinet smoke tall colour",
    });
    check(checks, failures, tall_ok, "could not create the tall colour target");

    if tall_ok {
        left := smoke_project(*camera, xyz(-0.8, 0.7, 0), 200, 320);
        id, ok := smoke_pick(instance, device, root, renderer, fixture.scene, tall_colour,
                            cast(u32) left[0], cast(u32) left[1], 1, 0);
        check(checks, failures, ok && id == fixture.pair_left_id,
              "a pick at the tall extent returned % (ok %)", id, ok);
        tgpu.release(*tall_colour);
    }

    if !cabinet_recreate_targets(root, renderer, SMOKE_WIDTH, SMOKE_HEIGHT) {
        check(checks, failures, false, "could not restore the wide targets");
        return;
    }

    support.orbit_set_aspect(*camera, cast(float) SMOKE_WIDTH / cast(float) SMOKE_HEIGHT);
    smoke_write_camera(root, renderer, *camera);

    left := smoke_project(*camera, xyz(-0.8, 0.7, 0), SMOKE_WIDTH, SMOKE_HEIGHT);
    id, ok := smoke_pick(instance, device, root, renderer, fixture.scene, colour,
                        cast(u32) left[0], cast(u32) left[1], 1, 0);
    check(checks, failures, ok && id == fixture.pair_left_id,
          "a pick after restoring the extent returned % (ok %)", id, ok);

    check(checks, failures, !cabinet_recreate_targets(root, renderer, 0, 100),
          "zero-size targets were accepted");

    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root) == stable,
              "the resize sequence changed the live record count from % to %", stable,
              tgpu.rootLiveCount(root));
    }
}

smoke_production_checks :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                            pick_state: *Cabinet_Pick_State, checks: *s64, failures: *s64) {
    width := cast(s32) 960;
    height := cast(s32) 360;
    scene := cabinet_source_scene();

    renderer, renderer_ok := cabinet_create_renderer(root, scene, SMOKE_FORMAT);
    check(checks, failures, renderer_ok, "could not create the production renderer");

    if !renderer_ok return;

    colour, colour_ok := tgpu.createTexture(root, .{
        width = width, height = height, format = SMOKE_FORMAT,
        usage = .RenderAttachment | .CopySrc, label = "picking cabinet production colour",
    });

    defer {
        cabinet_release_renderer(*renderer);
        tgpu.release(*colour);
    }

    check(checks, failures, colour_ok, "could not create the production colour target");

    if !colour_ok return;

    renderer.pick = pick_state;

    check(checks, failures, cabinet_recreate_targets(root, *renderer, width, height) &&
                           cabinet_write_objects(root, *renderer, scene),
          "could not prepare the production renderer");

    camera := cabinet_orbit_camera(cast(float) width / cast(float) height);
    if !smoke_write_camera(root, *renderer, camera) return;

    scene_frame := smoke_draw(instance, device, root, *renderer, scene, colour, null);
    defer array_free(scene_frame);

    check(checks, failures, scene_frame.count == width * height * 4,
          "the production scene did not render at % x %", width, height);

    if scene_frame.count != width * height * 4 return;

    body0 := smoke_project(camera, xyz(1.5, 69, 0), width, height);
    drawer0 := smoke_project(camera, xyz(10, 20, 1), width, height);
    handle0 := smoke_project(camera, xyz(23, 26, 3), width, height);
    body4 := smoke_project(camera, xyz(201.5, 69, 0), width, height);
    last_drawer := smoke_project(camera, xyz(210, 115, 1), width, height);
    last_handle := smoke_project(camera, xyz(223, 125, 3), width, height);

    id, ok := smoke_pick(instance, device, root, *renderer, scene, colour,
                         cast(u32) body0[0], cast(u32) body0[1], 1, 0);
    check(checks, failures, ok && id == 1, "the left cabinet body returned % (ok %)", id, ok);

    id, ok = smoke_pick(instance, device, root, *renderer, scene, colour,
                        cast(u32) drawer0[0], cast(u32) drawer0[1], 1, 0);
    check(checks, failures, ok && id == 2, "the left cabinet drawer returned % (ok %)", id, ok);

    id, ok = smoke_pick(instance, device, root, *renderer, scene, colour,
                        cast(u32) handle0[0], cast(u32) handle0[1], 1, 0);
    check(checks, failures, ok && id == 3, "the left cabinet handle returned % (ok %)", id, ok);

    id, ok = smoke_pick(instance, device, root, *renderer, scene, colour,
                        cast(u32) body4[0], cast(u32) body4[1], 1, 0);
    check(checks, failures, ok && id == 37, "the right cabinet body returned % (ok %)", id, ok);

    id, ok = smoke_pick(instance, device, root, *renderer, scene, colour,
                        cast(u32) last_drawer[0], cast(u32) last_drawer[1], 1, 0);
    check(checks, failures, ok && id == 44, "the last drawer returned % (ok %)", id, ok);

    id, ok = smoke_pick(instance, device, root, *renderer, scene, colour,
                        cast(u32) last_handle[0], cast(u32) last_handle[1], 1, 0);
    check(checks, failures, ok && id == 45, "the last handle returned % (ok %)", id, ok);

    support.orbit_drag(*camera, 35, -12);
    if !smoke_write_camera(root, *renderer, camera) return;

    orbited := smoke_draw(instance, device, root, *renderer, scene, colour, null);
    defer array_free(orbited);

    check(checks, failures, orbited.count == width * height * 4,
          "the orbited production scene did not render");

    if orbited.count == width * height * 4 {
        point := smoke_project(camera, xyz(201.5, 69, 0), width, height);
        id, ok = smoke_pick(instance, device, root, *renderer, scene, colour,
                            cast(u32) point[0], cast(u32) point[1], 1, 0);
        check(checks, failures, ok && id == 37,
              "after orbit the right cabinet body returned % (ok %)", id, ok);
    }
}

smoke_cleanup_checks :: (instance: WGPUInstance, root: *tgpu.Root, renderer: *Cabinet_Renderer,
                         scene: Cabinet_Scene, colour: tgpu.Texture, checks: *s64, failures: *s64) {
    #if tgpu.LEDGER_DEBUG {
        before := tgpu.rootLiveCount(root);
    }

    _, created := cabinet_create_renderer(root, scene, SMOKE_FORMAT,
                                          "assets/picking-cabinet/missing-edge.wgsl");

    check(checks, failures, !created, "a missing shader produced a renderer");

    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root) == before,
              "a failed renderer left % live records, expected %", tgpu.rootLiveCount(root), before);
    }

    request := Cabinet_Pick_Request.{ token = 1, generation = 0, x = 10, y = 10 };
    check(checks, failures, cabinet_record_frame(root, renderer, scene, colour.native_view, *request),
          "could not record the outstanding-map frame");

    cabinet_complete_pending_pick(instance, renderer);
    check(checks, failures, !renderer.pick.pending && !renderer.pick.done,
          "the shutdown path left a pick map outstanding");
}


