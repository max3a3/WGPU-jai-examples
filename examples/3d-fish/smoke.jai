// Headless 3D-fish checks: asset expansion and UV probes, ABI layouts, reset ranges, one CPU
// simulation step on an asymmetric fixture, ping-pong parity, controlled renders, input, preset
// transitions, resize, rejections and partial cleanup.
//
// Build with:
//   jaic -import_dir modules examples/3d-fish/smoke.jai -exe 3d_fish_smoke
#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "Math";
#import "File";
#import "Extensions/Image";
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";
#load "params.jai";
#load "schemas.jai";
#load "tgsl-helpers.jai";
#load "compute.jai";
#load "render.jai";
#load "load-model.jai";
#load "scene.jai";

SMOKE_FORMAT :: WGPUTextureFormat.RGBA8Unorm;
SMOKE_WIDTH :: 320;
SMOKE_HEIGHT :: 240;
SMOKE_FISH :: 8;
SMOKE_SEED :: 0.37;

// The GPU storage layout of one fish record: 48 bytes with the padded vec3f offsets.
Smoke_Model_Record :: struct {
    position: Vector3;
    pad0: float;
    direction: Vector3;
    scale: float;
    variant: float;
    applySinWave: u32;
    applySeaFog: u32;
    applySeaDesaturation: u32;
}

#assert size_of(Smoke_Model_Record) == 48;

// A differently named 48-byte record for the incompatible-storage rejection.
Smoke_Other_Record :: struct {
    position: Vector3;
    pad0: float;
    direction: Vector3;
    scale: float;
    variant: float;
    applySinWave: u32;
    applySeaFog: u32;
    applySeaDesaturation: u32;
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
    print("3d fish smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);
    if result != 0 exit(result);
}

smoke_main :: () -> s32 {
    args := get_command_line_arguments();
    defer free(args.data);
    png_path: string;

    index := 1;

    while index < args.count {
        if args[index] == "--png" && index + 1 < args.count {
            png_path = args[index + 1];
            index += 2;
        } else {
            print("usage: 3d_fish_smoke [--png PATH]\n");
            return 2;
        }
    }

    return ifx run_smoke(png_path) then cast(s32) 0 else 1;
}

run_smoke :: (png_path: string) -> bool {
    checks, failures: s64;

    instance := wgpuCreateInstance(null);

    if !instance {
        log_error("3d fish smoke: could not create a WebGPU instance");
        return false;
    }

    defer wgpuInstanceRelease(instance);

    adapter := webgpu_request_adapter(instance);

    if !adapter {
        log_error("3d fish smoke: no GPU adapter");
        return false;
    }

    defer wgpuAdapterRelease(adapter);

    device := support.request_device(instance, adapter);

    if !device {
        log_error("3d fish smoke: could not create a device");
        return false;
    }

    defer wgpuDeviceRelease(device);

    root, root_ok := tgpu.initFromDevice(device);

    if !root_ok return false;

    defer tgpu.destroy(*root);

    smoke_asset_checks(*checks, *failures);
    smoke_layout_checks(*checks, *failures);
    smoke_color_checks(instance, device, *root, *checks, *failures);
    smoke_loader_cleanup(*root, *checks, *failures);

    wgpuDevicePushErrorScope(device, .Validation);
    scene, scene_ok := fish_create(*root, SMOKE_FORMAT, SMOKE_FISH, SMOKE_WIDTH, SMOKE_HEIGHT);
    error_type, message := webgpu_pop_error_scope(instance, device);

    check(*checks, *failures, scene_ok && error_type == .NoError,
          "scene creation failed: % %", error_type, message);

    if !scene_ok return false;

    defer fish_release(*scene);

    scene.speed_multiplier = 1.0;
    scene.has_preset_deadline = false;

    smoke_reset(*root, instance, device, *scene, *checks, *failures);
    smoke_simulation(*root, instance, device, *scene, *checks, *failures);
    smoke_parity(*root, instance, device, *scene, *checks, *failures);
    smoke_render(*root, instance, device, *scene, png_path, *checks, *failures);
    smoke_input(*root, *scene, *checks, *failures);
    smoke_preset(*root, *scene, *checks, *failures);
    smoke_resize(*root, *scene, *checks, *failures);
    smoke_rejections(*root, instance, device, *checks, *failures);

    print("3d fish smoke: % checks, % failures\n", checks, failures);

    return failures == 0;
}

// --- Asset and ABI checks -----------------------------------------------------------------------

smoke_asset_checks :: (checks, failures: *s64) {
    fish, fish_ok := smoke_parse_asset(FISH_MODEL_PATH);
    floor, floor_ok := smoke_parse_asset(FLOOR_MODEL_PATH);

    check(checks, failures, fish_ok && fish.triangle_count == 438 && fish.vertices.count == 1314,
          "fish model has % vertices and % triangles, expected 1314 and 438", fish.vertices.count,
          fish.triangle_count);

    check(checks, failures, floor_ok && floor.triangle_count == 5000 && floor.vertices.count == 15000,
          "floor model has % vertices and % triangles, expected 15000 and 5000", floor.vertices.count,
          floor.triangle_count);

    if fish_ok {
        smoke_vertex_probe(fish.vertices[0], 0.342716, -0.462952, -0.059165,
                           0.0486, -0.1038, 0.9934, 0.460407, 0.329176,
                           "fish first vertex", checks, failures);
        smoke_vertex_probe(fish.vertices[fish.vertices.count - 1], -0.021531, -0.224018, 0.19461,
                           0.0266, -0.5476, 0.8363, 0.358589, 0.429932,
                           "fish last vertex", checks, failures);
    }

    if floor_ok {
        smoke_vertex_probe(floor.vertices[0], 33.345074, -1.602386, -35.415646,
                           -0.0732, 0.9765, 0.2027, 1.96, -1.0,
                           "floor first vertex", checks, failures);
    }

    if fish_ok array_free(fish.vertices);
    if floor_ok array_free(floor.vertices);

    fish_image, fish_image_ok := smoke_decode_image(FISH_TEXTURE_PATH);
    floor_image, floor_image_ok := smoke_decode_image(FLOOR_TEXTURE_PATH);

    check(checks, failures, fish_image_ok && fish_image.width == 512 && fish_image.height == 512,
          "fish texture decodes as % x %", fish_image.width, fish_image.height);
    check(checks, failures, floor_image_ok && floor_image.width == 677 && floor_image.height == 525,
          "floor texture decodes as % x %", floor_image.width, floor_image.height);

    if fish_image_ok smoke_shared_image(FISH_TEXTURE_PATH, fish_image, checks, failures);
    if floor_image_ok smoke_shared_image(FLOOR_TEXTURE_PATH, floor_image, checks, failures);
    if fish_image_ok deinit(*fish_image);
    if floor_image_ok deinit(*floor_image);

    quad := #string OBJ
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vt 0.25 0.75
vn 0 0 1
f -4/-1/-1 -3//-1 -2//-1 -1//-1
OBJ
    expanded, expanded_ok := obj_support.parse_obj(cast([] u8) quad);
    defer array_free(expanded.vertices);
    check(checks, failures, expanded_ok && expanded.vertices.count == 6 &&
          expanded.vertices[2].has_uv && expanded.vertices[2].uv.y == 0.25 &&
          !expanded.vertices[0].has_uv && expanded.vertices[0].position.y == 1,
          "shared OBJ parser changed negative indices, UVs or reversed fan order");

    malformed := tprint("%\nf 1//1 2//1 3//1/1\n", quad);
    rejected, parsed := obj_support.parse_obj(cast([] u8) malformed);
    check(checks, failures, !parsed && rejected.vertices.data == null && rejected.vertices.count == 0,
          "malformed OBJ tail did not return an empty mesh");
}

smoke_shared_image :: (path: string, expected: Image, checks, failures: *s64) {
    decoded, ok := obj_support.load_rgba8(path);
    defer obj_support.free_rgba8(*decoded);
    check(checks, failures, ok && decoded.format == .RGBA8 && decoded.width == expected.width &&
          decoded.height == expected.height && decoded.pixels.count == expected.pixels.count &&
          memcmp(decoded.pixels.data, expected.pixels.data, expected.pixels.count) == 0,
          "shared RGBA8 decode changed the pixels of '%'", path);
}

smoke_parse_asset :: (path: string) -> mesh: Fish_Mesh, success: bool {
    bytes, found := load_asset(path);
    if !found || bytes.count == 0 {
        if found array_free(bytes);
        log_error("3d fish smoke: could not read '%'", path);
        return .{}, false;
    }

    defer array_free(bytes);
    return parse_fish_obj(bytes);
}

smoke_decode_image :: (path: string) -> image: Image, success: bool {
    bytes, found := load_asset(path);
    if !found || bytes.count == 0 {
        if found array_free(bytes);
        return .{}, false;
    }

    defer array_free(bytes);

    decoded, ok, _ := decode_image_as(bytes, .RGBA8);
    if !ok return .{}, false;

    return decoded, true;
}

smoke_vertex_probe :: (vertex: Model_Vertex, px, py, pz, nx, ny, nz, u, v: float, label: string,
                       checks, failures: *s64) {
    check(checks, failures, smoke_vec3_near(vertex.modelPosition, .[px, py, pz], 0.0001) &&
                            smoke_vec3_near(vertex.modelNormal, .[nx, ny, nz], 0.0001) &&
                            abs(vertex.textureUV.x - u) <= 0.0001 &&
                            abs(vertex.textureUV.y - v) <= 0.0001,
          "% is (%, %, %)/(%, %, %)/(%, %), expected (%, %, %)/(%, %, %)/(%, %)", label,
          vertex.modelPosition.x, vertex.modelPosition.y, vertex.modelPosition.z,
          vertex.modelNormal.x, vertex.modelNormal.y, vertex.modelNormal.z,
          vertex.textureUV.x, vertex.textureUV.y,
          px, py, pz, nx, ny, nz, u, v);
}

smoke_layout_checks :: (checks, failures: *s64) {
    layout, derived := tgpu.storageLayout(ModelData);
    defer tgpu.release(*layout);

    check(checks, failures, derived && layout.size == 48 && layout.array_stride == 48,
          "ModelData storage is % bytes with a % stride", layout.size, layout.array_stride);

    if derived {
        expected_offsets := s64.[0, 16, 28, 32, 36, 40, 44];
        expected_types := string.["vec3f", "vec3f", "f32", "f32", "u32", "u32", "u32"];
        naming_ok := layout.fields.count == 7;

        for index: 0..6 {
            if index >= layout.fields.count {
                naming_ok = false;
                break;
            }

            field := layout.fields[index];

            if field.offset != expected_offsets[index] || field.wgsl_type != expected_types[index] {
                naming_ok = false;
            }
        }

        check(checks, failures, naming_ok, "ModelData field offsets or WGSL types do not match the ABI");
    }

    check(checks, failures, tgpu.uniformRecordMatches(camera_uniform_record(), Camera),
          "the Camera uniform record does not match its host type");
    check(checks, failures, tgpu.uniformRecordMatches(line3_uniform_record(), Line3),
          "the Line3 uniform record does not match its host type");
    check(checks, failures, tgpu.uniformRecordMatches(fish_behavior_uniform_record(), Fish_Behavior),
          "the FishBehaviorParams uniform record does not match its host type");
}

// Fixed-input probes through the production WGSL colour helpers: the six hue sectors, hue wrapping,
// extended saturation/value, and the fog mix.
smoke_color_checks :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, checks, failures: *s64) {
    layout, layout_ok := tgpu.bindGroupLayout(root, tgpu.Uniform_Binding.[
        tgpu.storageBufferBinding("results", u32, 7, .READ_WRITE, .Compute),
    ]);

    if !layout_ok {
        check(checks, failures, false, "could not create the colour probe layout");
        return;
    }

    defer tgpu.release(*layout);

    results, results_ok := tgpu.createScalarStorage(root, u32, 7);

    if !results_ok {
        check(checks, failures, false, "could not create the colour probe storage");
        return;
    }

    defer tgpu.release(*results);

    entries: [1] tgpu.Named_Entry = .[tgpu.namedStorageEntry("results", results)];
    group, group_ok := tgpu.createBindGroup(root, layout, entries);

    if !group_ok {
        check(checks, failures, false, "could not create the colour probe group");
        return;
    }

    defer tgpu.release(*group);

    pipeline, pipeline_ok := tgpu.createComputePipeline(root, FISH_COLOR_PROBE_SOURCE, *layout);

    if !pipeline_ok {
        check(checks, failures, false, "could not create the colour probe pipeline");
        return;
    }

    defer tgpu.release(*pipeline);

    if !tgpu.dispatchWorkgroups(pipeline, group, 1) {
        check(checks, failures, false, "the colour probe dispatch failed");
        return;
    }

    values: [7] u32;

    if !tgpu.read(instance, root, results, values) {
        check(checks, failures, false, "the colour probe readback failed");
        return;
    }

    smoke_check_color(values[0], 1.0, 0.0, 0.0, "hsv red", checks, failures);
    smoke_check_color(values[1], 0.0, 1.0, 0.0, "hsv green", checks, failures);
    smoke_check_color(values[2], 0.0, 0.0, 1.0, "hsv blue", checks, failures);
    smoke_check_color(values[3], 1.0, 1.0, 0.0, "hsv wrapped yellow", checks, failures);
    smoke_check_color(values[4], 0.0, 0.0, 1.0, "hsv negative blue", checks, failures);
    smoke_check_color(values[5], 0.5, 0.0, 0.0, "hsv extended saturation", checks, failures);

    fog_parameter := max(0.0, (20.0 - 1.5) * 0.2);
    fog_factor := fog_parameter / (1.0 + fog_parameter);
    fog_r := 1.0 * (1.0 - fog_factor) + BACKGROUND_COLOR.x * fog_factor;
    fog_g := 0.0 * (1.0 - fog_factor) + BACKGROUND_COLOR.y * fog_factor;
    fog_b := 0.0 * (1.0 - fog_factor) + BACKGROUND_COLOR.z * fog_factor;

    smoke_check_color(values[6], fog_r, fog_g, fog_b, "fogged fish", checks, failures);
}

smoke_check_color :: (packed: u32, r, g, b: float, label: string, checks, failures: *s64) {
    r_byte := cast(s32) (packed & 0xFF);
    g_byte := cast(s32) ((packed >> 8) & 0xFF);
    b_byte := cast(s32) ((packed >> 16) & 0xFF);
    alpha := cast(s32) (packed >> 24);

    check(checks, failures, near(r_byte, cast(s32) floor(r * 255.0 + 0.5), 1) &&
                            near(g_byte, cast(s32) floor(g * 255.0 + 0.5), 1) &&
                            near(b_byte, cast(s32) floor(b * 255.0 + 0.5), 1) && alpha == 255,
          "% is (%, %, %, %), expected (%, %, %)", label, r_byte, g_byte, b_byte, alpha,
          r, g, b);
}

// A missing texture releases the vertex buffer created before it; the host leak report confirms.
smoke_loader_cleanup :: (root: *tgpu.Root, checks, failures: *s64) {
    model, ok := load_fish_model(root, FISH_MODEL_PATH, "assets/3d-fish/missing.png");
    check(checks, failures, !ok, "a missing texture created a model");

    if ok {
        tgpu.release(*model.vertex_buffer);
        tgpu.release(*model.texture);
    }
}

// --- Reset and simulation -----------------------------------------------------------------------

smoke_reset :: (root: *tgpu.Root, instance: WGPUInstance, device: WGPUDevice, scene: *Fish_Scene,
                checks, failures: *s64) {
    if !fish_reset(root, scene, SMOKE_SEED, 10.0) {
        check(checks, failures, false, "the seeded reset dispatch failed");
        return;
    }

    bytes_0 := smoke_read_buffer(instance, device, root, scene.fish_buffers[0].buffer);
    bytes_1 := smoke_read_buffer(instance, device, root, scene.fish_buffers[1].buffer);
    defer array_free(bytes_0);
    defer array_free(bytes_1);

    expected := cast(s64) SMOKE_FISH * 48;

    if bytes_0.count != expected || bytes_1.count != expected {
        check(checks, failures, false, "reset readback has % and % bytes, expected %",
              bytes_0.count, bytes_1.count, expected);
        return;
    }

    check(checks, failures, memcmp(bytes_0.data, bytes_1.data, expected) == 0,
          "the reset wrote different records to the two buffers");

    in_range := true;
    flags_ok := true;

    for index: 0..SMOKE_FISH - 1 {
        record := smoke_record_at(bytes_0, index);

        if abs(record.position.x) > AQUARIUM_SIZE.x / 2.0 + 0.001 ||
           abs(record.position.y) > AQUARIUM_SIZE.y / 2.0 + 0.001 ||
           abs(record.position.z) > AQUARIUM_SIZE.z / 2.0 + 0.001 {
            in_range = false;
        }
        if abs(record.direction.x) > 0.0501 || abs(record.direction.y) > 0.0501 ||
           abs(record.direction.z) > 0.0501 {
            in_range = false;
        }
        if record.scale < FISH_MODEL_SCALE * 0.6 - 0.0001 || record.scale > FISH_MODEL_SCALE * 1.4 + 0.0001 ||
           record.variant < 0.0 || record.variant >= 1.0 {
            in_range = false;
        }
        if record.applySinWave != 1 || record.applySeaFog != 1 || record.applySeaDesaturation != 1 {
            flags_ok = false;
        }
    }

    check(checks, failures, in_range, "a reset record is outside the aquarium, direction, scale or variant range");
    check(checks, failures, flags_ok, "a reset record has the wrong static flags");
}

// A small asymmetric fixture with a CPU reference for one step. The GPU reads buffer 1 and writes
// buffer 0 when `odd` starts false.
smoke_simulation :: (root: *tgpu.Root, instance: WGPUInstance, device: WGPUDevice, scene: *Fish_Scene,
                     checks, failures: *s64) {
    fixtures := smoke_fixture_fish();
    defer array_free(fixtures);

    if !tgpu.write(root, scene.fish_buffers[0], fixtures) ||
       !tgpu.write(root, scene.fish_buffers[1], fixtures) {
        check(checks, failures, false, "could not write the simulation fixture");
        return;
    }

    ray: Line3;
    ray.origin = xyz(0.0, 0.0, 0.0);
    ray.dir = normalize(xyz(0.35, -0.1, 0.35));

    behavior := FISH_PRESET_DEFAULT;

    if !tgpu.write(root, scene.mouse_ray, ray) ||
       !tgpu.write(root, scene.fish_behavior, behavior) {
        check(checks, failures, false, "could not write the simulation inputs");
        return;
    }

    scene.odd = false;
    scene.speed_multiplier = 1.0;

    colour, colour_ok := smoke_target(root, SMOKE_WIDTH, SMOKE_HEIGHT);

    if !colour_ok {
        check(checks, failures, false, "could not create the simulation target");
        return;
    }

    defer tgpu.release(*colour);

    time_ms := 2000.0; // clamps to 999 in the shader

    if !fish_record_step(root, scene, colour.native_view, 0.0, time_ms, true) {
        check(checks, failures, false, "the simulation step failed");
        return;
    }

    bytes := smoke_read_buffer(instance, device, root, scene.fish_buffers[0].buffer);

    expected: [SMOKE_FISH] ModelData;
    fish_cpu_step(fixtures, expected, behavior, ray, time_ms);

    if bytes.count != cast(s64) SMOKE_FISH * 48 {
        check(checks, failures, false, "the simulation readback has % bytes", bytes.count);
        array_free(bytes);
        return;
    }

    matched := true;

    for index: 0..SMOKE_FISH - 1 {
        actual := smoke_record_at(bytes, index);
        want := expected[index];

        if !smoke_vec3_near(actual.position, .[want.position.x, want.position.y, want.position.z], 0.0005) ||
           !smoke_vec3_near(actual.direction, .[want.direction.x, want.direction.y, want.direction.z], 0.0005) ||
           actual.scale != want.scale || actual.variant != want.variant ||
           actual.applySinWave != want.applySinWave || actual.applySeaFog != want.applySeaFog ||
           actual.applySeaDesaturation != want.applySeaDesaturation {
            matched = false;
        }
    }

    check(checks, failures, matched, "the GPU step does not match the CPU reference");
    array_free(bytes);

    // All-zero directions and an inactive ray must still produce finite values.
    degenerate: [SMOKE_FISH] ModelData;
    for index: 0..SMOKE_FISH - 1 {
        degenerate[index] = fixtures[index];
        degenerate[index].direction = xyz(0.0, 0.0, 0.0);
    }

    inactive: Line3;

    tgpu.write(root, scene.fish_buffers[0], degenerate);
    tgpu.write(root, scene.fish_buffers[1], degenerate);
    tgpu.write(root, scene.mouse_ray, inactive);

    if !fish_record_step(root, scene, colour.native_view, 0.0, 16.0, true) {
        check(checks, failures, false, "the degenerate simulation step failed");
        return;
    }

    bytes = smoke_read_buffer(instance, device, root, scene.fish_buffers[0].buffer);

    finite := bytes.count == cast(s64) SMOKE_FISH * 48;

    if finite {
        for index: 0..SMOKE_FISH - 1 {
            record := smoke_record_at(bytes, index);

            if !is_finite(record.position.x) || !is_finite(record.position.y) ||
               !is_finite(record.position.z) || !is_finite(record.direction.x) ||
               !is_finite(record.direction.y) || !is_finite(record.direction.z) {
                finite = false;
            }
        }
    }

    check(checks, failures, finite, "the degenerate inputs produced a non-finite record");
    array_free(bytes);
}

// Mirrors the WGSL simulation on the CPU for the small fixture.
fish_cpu_step :: (fish: [] ModelData, output: [] ModelData, behavior: Fish_Behavior, ray: Line3,
                  time_ms: float) {
    for fish_index: 0..fish.count - 1 {
        current := fish[fish_index];
        separation := xyz(0.0, 0.0, 0.0);
        alignment := xyz(0.0, 0.0, 0.0);
        alignment_count: s64;
        cohesion := xyz(0.0, 0.0, 0.0);
        cohesion_count: s64;

        separation_dist2 := behavior.separationDist * behavior.separationDist;
        alignment_dist2 := behavior.alignmentDist * behavior.alignmentDist;
        cohesion_dist2 := behavior.cohesionDist * behavior.cohesionDist;

        for fish {
            if it_index == fish_index continue;

            other := it;
            delta := current.position - other.position;
            dist2 := dot(delta, delta);

            if dist2 < separation_dist2 separation += delta;
            if dist2 < alignment_dist2 {
                alignment += other.direction;
                alignment_count += 1;
            }
            if dist2 < cohesion_dist2 {
                cohesion += other.position;
                cohesion_count += 1;
            }
        }

        if alignment_count > 0 alignment /= cast(float) alignment_count;
        if cohesion_count > 0 cohesion = cohesion / cast(float) cohesion_count - current.position;

        wall := fish_cpu_wall_repulsion(current.position);
        ray_repulsion := xyz(0.0, 0.0, 0.0);

        if dot(ray.dir, ray.dir) > 0.0 {
            point_vector := current.position - ray.origin;
            projection := ray.origin + ray.dir * dot(point_vector, ray.dir);
            diff := current.position - projection;
            diff_length := length(diff);

            if diff_length > 0.0 {
                limit := FISH_MOUSE_RAY_REPULSION_DISTANCE;
                strength := pow(2.0, clamp(limit - diff_length, 0.0, limit)) - 1.0;
                ray_repulsion = normalize(diff) * strength;
            }
        }

        direction := current.direction;
        direction += separation * behavior.separationStr;
        direction += alignment * behavior.alignmentStr;
        direction += cohesion * behavior.cohesionStr;
        direction += wall * FISH_WALL_REPULSION_STRENGTH;
        direction += ray_repulsion * FISH_MOUSE_RAY_REPULSION_STRENGTH;

        previous_speed := clamp(length(current.direction), 0.0, 0.01);

        if length(direction) > 0.0 direction = normalize(direction) * previous_speed;
        else direction = xyz(0.0, 0.0, 0.0);

        translation := direction * (min(999.0, time_ms) / 8.0);

        next := current;
        next.position = current.position + translation;
        next.direction = direction;
        output[fish_index] = next;
    }
}

fish_cpu_wall_repulsion :: (position: Vector3) -> Vector3 {
    result := xyz(0.0, 0.0, 0.0);
    margin := FISH_WALL_REPULSION_DISTANCE;
    halves := AQUARIUM_SIZE * 0.5;

    if position.x > halves.x - margin result.x -= position.x - (halves.x - margin);
    if position.x < -halves.x + margin result.x += -halves.x + margin - position.x;
    if position.y > halves.y - margin result.y -= position.y - (halves.y - margin);
    if position.y < -halves.y + margin result.y += -halves.y + margin - position.y;
    if position.z > halves.z - margin result.z -= position.z - (halves.z - margin);
    if position.z < -halves.z + margin result.z += -halves.z + margin - position.z;

    return result;
}

// Two fish near opposite walls, one above and one at the far wall, a close pair for every neighbor
// term, and two far fish.
smoke_fixture_fish :: () -> [] ModelData {
    fish: [..] ModelData;
    array_resize(*fish, SMOKE_FISH);

    for index: 0..SMOKE_FISH - 1 {
        fish[index] = smoke_hidden_record();
        fish[index].position = xyz(cast(float) index * 0.2, 0.0, 0.0);
        fish[index].direction = xyz(0.01, 0.0, 0.0);
        fish[index].scale = FISH_MODEL_SCALE;
        fish[index].variant = 0.5;
        fish[index].applySinWave = 1;
        fish[index].applySeaFog = 1;
        fish[index].applySeaDesaturation = 1;
    }

    fish[0].position = xyz(4.95, 0.0, 0.0);
    fish[1].position = xyz(-4.95, 0.0, 0.0);
    fish[2].position = xyz(0.0, 1.95, 0.0);
    fish[3].position = xyz(0.0, 0.0, -4.95);
    fish[4].position = xyz(0.3, 0.0, 0.3);
    fish[5].position = xyz(0.35, 0.0, 0.35);
    fish[6].position = xyz(3.0, 1.0, 3.0);
    fish[7].position = xyz(-3.0, -1.0, -3.0);

    return fish;
}

smoke_hidden_record :: () -> ModelData {
    record: ModelData;
    record.position = xyz(0.0, -1000.0, 0.0);
    record.direction = xyz(1.0, 0.0, 0.0);
    record.scale = 0.001;
    record.variant = 0.5;
    record.applySinWave = 0;
    record.applySeaFog = 0;
    record.applySeaDesaturation = 0;
    return record;
}

smoke_visible_record :: (position, direction: Vector3, scale: float) -> ModelData {
    record := smoke_hidden_record();
    record.position = position;
    record.direction = direction;
    record.scale = scale;
    return record;
}

// --- Ping-pong parity ---------------------------------------------------------------------------

smoke_parity :: (root: *tgpu.Root, instance: WGPUInstance, device: WGPUDevice, scene: *Fish_Scene,
                 checks, failures: *s64) {
    first: [SMOKE_FISH] ModelData;
    second: [SMOKE_FISH] ModelData;

    for index: 0..SMOKE_FISH - 1 {
        first[index] = smoke_hidden_record();
        second[index] = smoke_hidden_record();
    }

    first[0] = smoke_visible_record(xyz(-1.0, 0.0, -1.0), xyz(0.01, 0.0, 0.0), 2.0);
    second[0] = smoke_visible_record(xyz(1.0, 0.0, 1.0), xyz(0.01, 0.0, 0.0), 2.0);

    tgpu.write(root, scene.fish_buffers[0], first);
    tgpu.write(root, scene.fish_buffers[1], second);

    behavior := FISH_PRESET_DEFAULT;
    ray: Line3;
    tgpu.write(root, scene.fish_behavior, behavior);
    tgpu.write(root, scene.mouse_ray, ray);

    scene.odd = false;
    scene.speed_multiplier = 1.0;

    colour, colour_ok := smoke_target(root, SMOKE_WIDTH, SMOKE_HEIGHT);

    if !colour_ok {
        check(checks, failures, false, "could not create the parity target");
        return;
    }

    defer tgpu.release(*colour);

    // A pre-submit failure must not advance parity.
    parity_before := scene.odd;

    check(checks, failures, !fish_record_step(root, scene, null, 0.0, 0.0, true),
          "a null colour view was accepted");
    check(checks, failures, scene.odd == parity_before, "a failed frame advanced the parity flag");

    delta_ms := 999.0;

    if !fish_record_step(root, scene, colour.native_view, 0.0, delta_ms, true) {
        check(checks, failures, false, "parity step 1 failed");
        return;
    }

    check(checks, failures, scene.odd, "the first step did not advance the parity flag");

    bytes_a := smoke_read_buffer(instance, device, root, scene.fish_buffers[0].buffer);
    bytes_b := smoke_read_buffer(instance, device, root, scene.fish_buffers[1].buffer);

    if bytes_a.count != cast(s64) SMOKE_FISH * 48 || bytes_b.count != cast(s64) SMOKE_FISH * 48 {
        check(checks, failures, false, "the parity step 1 readback is short");
        array_free(bytes_a);
        array_free(bytes_b);
        return;
    }

    a_after_1 := smoke_record_at(bytes_a, 0);
    b_after_1 := smoke_record_at(bytes_b, 0);
    step := 0.01 * min(999.0, delta_ms) / 8.0;

    // Frame 1 reads buffer 1 (writes buffer 0) and leaves buffer 1 untouched.
    check(checks, failures, near_float(b_after_1.position.x, second[0].position.x, 0.0002) &&
                            near_float(a_after_1.position.x, second[0].position.x + step, 0.0002),
          "parity step 1 read the wrong buffer: buffer 0 has %, buffer 1 has %",
          a_after_1.position.x, b_after_1.position.x);

    smoke_check_static_fields(a_after_1, second[0], "buffer 0 after step 1", checks, failures);
    smoke_check_static_fields(b_after_1, second[0], "buffer 1 after step 1", checks, failures);

    pixels_1 := webgpu_read_texture(instance, device, root.queue, colour.native_texture,
                                    SMOKE_WIDTH, SMOKE_HEIGHT);

    if !fish_record_step(root, scene, colour.native_view, 0.0, delta_ms, true) {
        check(checks, failures, false, "parity step 2 failed");
        array_free(pixels_1);
        array_free(bytes_a);
        array_free(bytes_b);
        return;
    }

    pixels_2 := webgpu_read_texture(instance, device, root.queue, colour.native_texture,
                                    SMOKE_WIDTH, SMOKE_HEIGHT);

    array_free(bytes_a);
    array_free(bytes_b);

    bytes_b = smoke_read_buffer(instance, device, root, scene.fish_buffers[1].buffer);
    b_after_2 := smoke_record_at(bytes_b, 0);

    check(checks, failures, near_float(b_after_2.position.x, second[0].position.x + 2.0 * step, 0.0002),
          "parity step 2 did not write the simulated state into buffer 1: buffer 1 has %",
          b_after_2.position.x);
    smoke_check_static_fields(b_after_2, second[0], "buffer 1 after step 2", checks, failures);

    array_free(bytes_b);

    if pixels_1.count == pixels_2.count && pixels_1.count > 0 {
        check(checks, failures, memcmp(pixels_1.data, pixels_2.data, pixels_1.count) != 0,
              "the two parity frames rendered identically");
    } else {
        check(checks, failures, false, "the parity frames did not read back");
    }

    array_free(pixels_1);
    array_free(pixels_2);
}

smoke_check_static_fields :: (record: Smoke_Model_Record, expected: ModelData, label: string,
                                checks, failures: *s64) {
    check(checks, failures, record.scale == expected.scale && record.variant == expected.variant &&
                            record.applySinWave == expected.applySinWave &&
                            record.applySeaFog == expected.applySeaFog &&
                            record.applySeaDesaturation == expected.applySeaDesaturation,
          "% changed scale, variant or flags", label);
}

// --- Controlled renders -------------------------------------------------------------------------

smoke_render :: (root: *tgpu.Root, instance: WGPUInstance, device: WGPUDevice, scene: *Fish_Scene,
                 png_path: string, checks, failures: *s64) {
    colour, colour_ok := smoke_target(root, SMOKE_WIDTH, SMOKE_HEIGHT);

    if !colour_ok {
        check(checks, failures, false, "could not create the render target");
        return;
    }

    defer tgpu.release(*colour);

    fixture: [SMOKE_FISH] ModelData;

    for index: 0..SMOKE_FISH - 1 fixture[index] = smoke_hidden_record();

    fixture[0] = smoke_visible_record(xyz(0.0, 0.0, 0.0), xyz(1.0, 0.0, 0.0), 2.0);

    if !smoke_write_fixture(root, scene, fixture) return;
    if !smoke_render_now(root, scene, colour, 0.0) return;

    pixels := webgpu_read_texture(instance, device, root.queue, colour.native_texture,
                                  SMOKE_WIDTH, SMOKE_HEIGHT);

    if pixels.count != SMOKE_WIDTH * SMOKE_HEIGHT * 4 {
        check(checks, failures, false, "the render frame has % bytes", pixels.count);
        array_free(pixels);
        return;
    }

    sky := pixel_at(pixels, SMOKE_WIDTH, 4, 4);
    center := pixel_at(pixels, SMOKE_WIDTH, SMOKE_WIDTH / 2, SMOKE_HEIGHT / 2);
    floor_pixel := pixel_at(pixels, SMOKE_WIDTH, SMOKE_WIDTH / 2, SMOKE_HEIGHT - 8);

    check(checks, failures, near(sky[0], cast(s32) floor(BACKGROUND_COLOR.x * 255.0 + 0.5), 2) &&
                            near(sky[1], cast(s32) floor(BACKGROUND_COLOR.y * 255.0 + 0.5), 2) &&
                            near(sky[2], cast(s32) floor(BACKGROUND_COLOR.z * 255.0 + 0.5), 2) && sky[3] == 255,
          "the sky is (%, %, %, %), expected the background", sky[0], sky[1], sky[2], sky[3]);

    check(checks, failures, !(floor_pixel[0] == sky[0] && floor_pixel[1] == sky[1] && floor_pixel[2] == sky[2]) && floor_pixel[3] == 255,
          "the floor probe is (%, %, %, %), expected textured floor", floor_pixel[0], floor_pixel[1], floor_pixel[2], floor_pixel[3]);

    check(checks, failures, !(center[0] == sky[0] && center[1] == sky[1] && center[2] == sky[2]) && center[3] == 255,
          "the fish probe is (%, %, %, %), expected a lit fish", center[0], center[1], center[2], center[3]);

    if png_path.count {
        image := Image.{ width = SMOKE_WIDTH, height = SMOKE_HEIGHT, format = .RGBA8, pixels = pixels };
        png := encode_png(image);
        defer array_free(png);
        check(checks, failures, write_entire_file(png_path, png.data, png.count), "could not write %", png_path);
    }

    array_free(pixels);

    smoke_wave_render(root, instance, device, scene, colour, checks, failures);
}

smoke_wave_render :: (root: *tgpu.Root, instance: WGPUInstance, device: WGPUDevice, scene: *Fish_Scene,
                      colour: tgpu.Texture, checks, failures: *s64) {
    fixture: [SMOKE_FISH] ModelData;

    for index: 0..SMOKE_FISH - 1 fixture[index] = smoke_hidden_record();

    fixture[0] = smoke_visible_record(xyz(0.0, 0.0, 0.0), xyz(1.0, 0.0, 0.0), 2.0);
    fixture[0].applySinWave = 1;
    fixture[0].applySeaFog = 1;
    fixture[0].applySeaDesaturation = 1;

    if !smoke_write_fixture(root, scene, fixture) return;
    if !smoke_render_now(root, scene, colour, 0.0) return;

    first := webgpu_read_texture(instance, device, root.queue, colour.native_texture,
                                 SMOKE_WIDTH, SMOKE_HEIGHT);

    if !smoke_render_now(root, scene, colour, 1000.0) {
        array_free(first);
        return;
    }

    second := webgpu_read_texture(instance, device, root.queue, colour.native_texture,
                                  SMOKE_WIDTH, SMOKE_HEIGHT);

    if first.count == second.count && first.count > 0 {
        check(checks, failures, memcmp(first.data, second.data, first.count) != 0,
              "the wave frames at two times are identical");
    } else {
        check(checks, failures, false, "the wave frames did not read back");
    }

    array_free(first);
    array_free(second);
}

smoke_write_fixture :: (root: *tgpu.Root, scene: *Fish_Scene, fixture: [] ModelData) -> bool {
    if !tgpu.write(root, scene.fish_buffers[0], fixture) return false;

    // Duplicate into the second buffer so a redraw at either parity sees the same fixture.
    return tgpu.write(root, scene.fish_buffers[1], fixture);
}

// Writes the camera and time uniforms, then renders the current buffer without simulating.
smoke_render_now :: (root: *tgpu.Root, scene: *Fish_Scene, colour: tgpu.Texture, time_ms: float) -> bool {
    if !tgpu.write(root, scene.current_time, time_ms) return false;
    if !tgpu.write(root, scene.time_passed, 0.0) return false;
    if !tgpu.write(root, scene.camera, fish_camera_value(scene)) return false;

    return fish_record_redraw(root, scene, colour.native_view);
}

// --- Input --------------------------------------------------------------------------------------

smoke_input :: (root: *tgpu.Root, scene: *Fish_Scene, checks, failures: *s64) {
    camera_position := scene.camera_position;

    center, center_ok := fish_mouse_ray(scene, 160.0, 120.0, 320.0, 240.0, SMOKE_WIDTH, SMOKE_HEIGHT);
    off_center, off_center_ok := fish_mouse_ray(scene, 300.0, 40.0, 320.0, 240.0, SMOKE_WIDTH, SMOKE_HEIGHT);

    check(checks, failures, center_ok && off_center_ok &&
                            near_float(length(center.dir), 1.0, 0.001) &&
                            near_float(length(off_center.dir), 1.0, 0.001) &&
                            !smoke_vec3_near(center.dir, .[off_center.dir.x, off_center.dir.y, off_center.dir.z], 0.01),
          "the center and off-center rays are not distinct normalized directions");

    target_before := scene.target;

    check(checks, failures, fish_update_camera_target(scene, 20.0, 0.0, 320.0, 240.0),
          "the camera target update failed");
    check(checks, failures, !smoke_vec3_near(scene.target, .[target_before.x, target_before.y, target_before.z], 0.001),
          "the camera target did not move");
    check(checks, failures, smoke_vec3_near(scene.camera_position,
                                            .[camera_position.x, camera_position.y, camera_position.z], 0.0001),
          "the fixed eye moved");

    after_drag, after_ok := fish_mouse_ray(scene, 160.0, 120.0, 320.0, 240.0, SMOKE_WIDTH, SMOKE_HEIGHT);

    check(checks, failures, after_ok && center_ok &&
                            !smoke_vec3_near(center.dir, .[after_drag.dir.x, after_drag.dir.y, after_drag.dir.z], 0.01),
          "the ray did not change after the camera target moved");

    // Extreme drags clamp yaw and pitch.
    fish_update_camera_target(scene, 100_000.0, 100_000.0, 320.0, 240.0);
    check(checks, failures, scene.yaw <= (PI / 4.0) * 2.2 + 0.0001 && scene.yaw >= (PI / 4.0) * -0.2 - 0.0001 &&
                            scene.pitch <= PI / 4.0 + 0.0001 && scene.pitch >= -PI / 4.0 - 0.0001,
          "the drag clamps left yaw %, pitch %", scene.yaw, scene.pitch);

    // Ordered two-pointer batch: a second touch cannot take over the first drag, and capture loss
    // releases only the matching pointer.
    scene.yaw = 0.0;
    scene.pitch = 0.0;

    events: [..] support.Pointer_Event;
    defer array_free(events);

    smoke_add_event(*events, .DOWN, .MOUSE, 1, 100.0, 100.0, 0);
    smoke_add_event(*events, .DOWN, .TOUCH, 2, 200.0, 100.0, 0);
    smoke_add_event(*events, .MOVE, .TOUCH, 2, 250.0, 100.0, 0);
    smoke_add_event(*events, .MOVE, .MOUSE, 1, 110.0, 100.0, 0);
    smoke_add_event(*events, .LOST_CAPTURE, .MOUSE, 1, 110.0, 100.0, 0);

    input: Fish_Input;
    input.events = events;

    if !fish_apply_pointer_events(*input, root, scene, 320.0, 240.0, SMOKE_WIDTH, SMOKE_HEIGHT) {
        check(checks, failures, false, "the pointer event batch failed");
        return;
    }

    // Only the matching 10-pixel move contributed; the second touch's 50-pixel move did not.
    check(checks, failures, near_float(scene.yaw, (10.0 / 320.0) * 2.5, 0.0001),
          "the two-pointer batch left yaw %, expected the matching move only", scene.yaw);
    check(checks, failures, !input.drag_active, "capture loss left the previous drag active");

    yaw_after_loss := scene.yaw;
    events.count = 0;
    smoke_add_event(*events, .MOVE, .MOUSE, 1, 210.0, 100.0, 0);
    input.events = events;

    if !fish_apply_pointer_events(*input, root, scene, 320.0, 240.0, SMOKE_WIDTH, SMOKE_HEIGHT) {
        check(checks, failures, false, "the post-capture pointer batch failed");
        return;
    }

    check(checks, failures, near_float(scene.yaw, yaw_after_loss, 0.0001),
          "a hover after capture loss resumed the drag: % -> %", yaw_after_loss, scene.yaw);

    // A valid press produces a retained ray sample; zero extents skip, restored extents refresh.
    input.ray_valid = true;
    input.ray_pending = true;
    input.ray_x = 160.0;
    input.ray_y = 120.0;
    input.client_width = 320.0;
    input.client_height = 240.0;

    check(checks, failures, fish_refresh_ray(root, scene, *input, 0, 0),
          "a zero extent made the retained ray fatal");
    check(checks, failures, input.ray_pending, "a skipped sample lost its pending state");
    check(checks, failures, fish_refresh_ray(root, scene, *input, 400, 200),
          "the retained ray did not refresh for restored extents");
    check(checks, failures, !input.ray_pending, "a successful ray refresh stayed pending");
}

smoke_add_event :: (events: *[..] support.Pointer_Event, kind: support.Pointer_Kind,
                    source: support.Pointer_Source, pointer_id: u32, x, y: float, button: u32) {
    event: support.Pointer_Event;
    event.kind = kind;
    event.source = source;
    event.pointer_id = pointer_id;
    event.x = x;
    event.y = y;
    event.button = button;
    array_add(events, event);
}

// --- Preset -------------------------------------------------------------------------------------

smoke_preset :: (root: *tgpu.Root, scene: *Fish_Scene, checks, failures: *s64) {
    if !fish_reset(root, scene, SMOKE_SEED, 10.0) {
        check(checks, failures, false, "the preset reset failed");
        return;
    }

    check(checks, failures, near_float(scene.speed_multiplier, 3.0, 0.0001),
          "a reset did not switch to speed 3");
    check(checks, failures, near_float(scene.preset_deadline, 10.3, 0.0001),
          "a reset set the deadline to %", scene.preset_deadline);

    if !fish_update_preset(root, scene, 10.29) {
        check(checks, failures, false, "the early preset update failed");
        return;
    }

    check(checks, failures, near_float(scene.speed_multiplier, 3.0, 0.0001),
          "the preset restored before 300 ms");

    if !fish_update_preset(root, scene, 10.31) {
        check(checks, failures, false, "the late preset update failed");
        return;
    }

    check(checks, failures, near_float(scene.speed_multiplier, 1.0, 0.0001) && !scene.has_preset_deadline,
          "the default preset was not restored after 300 ms");

    if !fish_reset(root, scene, SMOKE_SEED, 20.0) {
        check(checks, failures, false, "the repeated reset failed");
        return;
    }

    check(checks, failures, near_float(scene.preset_deadline, 20.3, 0.0001),
          "a repeated reset did not restart the deadline");
}

// --- Resize and rejections ----------------------------------------------------------------------

smoke_resize :: (root: *tgpu.Root, scene: *Fish_Scene, checks, failures: *s64) {
    if !fish_resize(root, scene, 400, 200) {
        check(checks, failures, false, "the wide resize failed");
        return;
    }

    check(checks, failures, scene.renderer.depth_width == 400 && scene.renderer.depth_height == 200 &&
                            near_float(scene.aspect, 2.0, 0.0001),
          "the wide resize left % x % depth at aspect %", scene.renderer.depth_width,
          scene.renderer.depth_height, scene.aspect);

    if !fish_resize(root, scene, 64, 64) {
        check(checks, failures, false, "the small resize failed");
        return;
    }

    check(checks, failures, scene.renderer.depth_width == 64 && scene.renderer.depth_height == 64,
          "the small resize left % x % depth", scene.renderer.depth_width, scene.renderer.depth_height);

    previous_width := scene.renderer.depth_width;
    check(checks, failures, !fish_resize(root, scene, 0, 0), "a zero extent was accepted");
    check(checks, failures, scene.renderer.depth_width == previous_width, "a zero extent replaced the depth target");

    fish_resize(root, scene, SMOKE_WIDTH, SMOKE_HEIGHT);
}

smoke_rejections :: (root: *tgpu.Root, instance: WGPUInstance, device: WGPUDevice, checks, failures: *s64) {
    layout, layout_ok := fish_create_compute_layout(root, SMOKE_FISH);

    if !layout_ok {
        check(checks, failures, false, "could not create the rejection compute layout");
        return;
    }

    defer tgpu.release(*layout);

    pipeline, pipeline_ok := tgpu.createComputePipeline(root, FISH_COMPUTE_SOURCE, *layout);

    if !pipeline_ok {
        check(checks, failures, false, "could not create the rejection compute pipeline");
        return;
    }

    defer tgpu.release(*pipeline);

    good_a, good_a_ok := tgpu.createMutable(root, ModelData, SMOKE_FISH);
    good_b, good_b_ok := tgpu.createMutable(root, ModelData, SMOKE_FISH);
    short, short_ok := tgpu.createMutable(root, ModelData, SMOKE_FISH - 1);
    other, other_ok := tgpu.createMutable(root, Smoke_Other_Record, SMOKE_FISH);

    if !good_a_ok || !good_b_ok || !short_ok || !other_ok {
        check(checks, failures, false, "could not create the rejection buffers");
        return;
    }

    defer tgpu.release(*good_a);
    defer tgpu.release(*good_b);
    defer tgpu.release(*short);
    defer tgpu.release(*other);

    // Too few records and a different element type, against a one-binding layout.
    single_layout, single_ok := tgpu.bindGroupLayout(root, tgpu.Uniform_Binding.[
        tgpu.storageBufferBinding("data", ModelData, SMOKE_FISH, .READ_ONLY, .Compute),
    ]);

    if !single_ok {
        check(checks, failures, false, "could not create the rejection layout");
        return;
    }

    defer tgpu.release(*single_layout);

    short_entries: [1] tgpu.Named_Entry = .[tgpu.namedStorageEntry("data", short)];
    _, short_group_ok := tgpu.createBindGroup(root, single_layout, short_entries);
    check(checks, failures, !short_group_ok, "a short storage allocation was accepted");

    wrong_entries: [1] tgpu.Named_Entry = .[tgpu.namedStorageEntry("data", other)];
    _, wrong_group_ok := tgpu.createBindGroup(root, single_layout, wrong_entries);
    check(checks, failures, !wrong_group_ok, "a differently typed storage allocation was accepted");

    // Read/write aliasing: both bindings name the same allocation.
    ray_value: Line3;
    ray, ray_ok := tgpu.createUniform(root, Line3, ray_value, line3_uniform_record());
    time, time_ok := tgpu.createUniform(root, float32, 0.0);
    behavior, behavior_ok := tgpu.createUniform(root, Fish_Behavior, FISH_PRESET_DEFAULT,
                                                fish_behavior_uniform_record());

    if !ray_ok || !time_ok || !behavior_ok {
        check(checks, failures, false, "could not create the rejection uniforms");
        return;
    }

    defer tgpu.release(*ray);
    defer tgpu.release(*time);
    defer tgpu.release(*behavior);

    aliased := Fish_Compute_Resources.{
        currentFishData = good_a,
        nextFishData = good_a,
        mouseRay = ray,
        timePassed = time,
        fishBehavior = behavior,
    };

    alias_group, alias_group_ok := tgpu.createBindGroup(root, layout, aliased);

    if alias_group_ok {
        defer tgpu.release(*alias_group);
        _, dispatch_ok := tgpu.prepareComputeDispatch(pipeline, alias_group, 1);
        check(checks, failures, !dispatch_ok, "a read/write alias was accepted");
    } else {
        check(checks, failures, false, "the aliased group could not be created for the alias check");
    }

    // A released buffer cannot be bound.
    tgpu.release(*short);
    released_resources := Fish_Compute_Resources.{ currentFishData = short, nextFishData = good_b };
    _, released_ok := tgpu.createBindGroup(root, layout, released_resources);
    check(checks, failures, !released_ok, "a released storage allocation was accepted");
}

// --- Helpers ------------------------------------------------------------------------------------

smoke_target :: (root: *tgpu.Root, width, height: s32) -> target: tgpu.Texture, success: bool {
    return tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = SMOKE_FORMAT,
        usage = .RenderAttachment | .CopySrc,
        label = "3d fish smoke colour",
    });
}

smoke_read_buffer :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                      buffer: tgpu.Buffer) -> [] u8 {
    byte_size := buffer.byte_size;

    desc: WGPUBufferDescriptor;
    desc.label = to_string_view("3d fish readback");
    desc.usage = .MapRead | .CopyDst;
    desc.size = byte_size;

    staging := wgpuDeviceCreateBuffer(device, *desc);
    if !staging return .[];

    defer wgpuBufferRelease(staging);

    encoder := wgpuDeviceCreateCommandEncoder(device, null);
    if !encoder return .[];

    defer wgpuCommandEncoderRelease(encoder);

    wgpuCommandEncoderCopyBufferToBuffer(encoder, buffer.native_buffer, 0, staging, 0, byte_size);

    commands := wgpuCommandEncoderFinish(encoder, null);
    if !commands return .[];

    defer wgpuCommandBufferRelease(commands);

    wgpuQueueSubmit(root.queue, 1, *commands);

    if !webgpu_map_buffer(instance, staging, .Read, 0, byte_size) return .[];

    mapped := cast(*u8) wgpuBufferGetConstMappedRange(staging, 0, byte_size);
    bytes: [] u8;

    if mapped {
        array_resize(*bytes, cast(s64) byte_size, initialize = false);
        memcpy(bytes.data, mapped, cast(s64) byte_size);
    }

    wgpuBufferUnmap(staging);
    return bytes;
}

smoke_record_at :: (bytes: [] u8, index: s64) -> Smoke_Model_Record {
    record: Smoke_Model_Record;
    memcpy(*record, bytes.data + index * 48, 48);
    return record;
}

smoke_vec3_near :: (value: Vector3, expected: [3] float, tolerance: float) -> bool {
    return abs(value.x - expected[0]) <= tolerance && abs(value.y - expected[1]) <= tolerance &&
           abs(value.z - expected[2]) <= tolerance;
}

near_float :: (value, expected, tolerance: float) -> bool {
    return abs(value - expected) <= tolerance;
}

pixel_at :: (pixels: [] u8, width, x, y: s32) -> [4] s32 {
    base := (y * width + x) * 4;
    return .[cast(s32) pixels[base], cast(s32) pixels[base + 1],
             cast(s32) pixels[base + 2], cast(s32) pixels[base + 3]];
}

near :: (value, expected, tolerance: s32) -> bool {
    return abs(value - expected) <= tolerance;
}

check :: (checks: *s64, failures: *s64, ok: bool, message: string, args: ..Any) {
    checks.* += 1;
    if ok return;
    failures.* += 1;
    print("FAIL: %\n", tprint(message, ..args));
}
