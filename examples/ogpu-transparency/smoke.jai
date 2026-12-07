// Offscreen smoke for the transparency example: production scene, transparent ordering,
// compositing, texture sampling, depth masking and failure cleanup.
#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "Math";
#import "Extensions/WebGPU";
support :: #import "Example_Support";
ogpu :: #import "OGPU";
#load "sort_transparency.jai";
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
    print("ogpu transparency smoke memory: % allocations, % bytes leaked\n", count, bytes);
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

check_close_u8 :: (actual: u8, expected: s32, tolerance: s32, message: string) -> bool {
    return check(abs(cast(s32) actual - expected) <= tolerance, "%: got %, expected %", message,
                 actual, expected);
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
    print("ogpu transparency smoke: % checks, % failed\n", checks, failures);
    return ok && failures == 0;
}

run_checks :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    if !check_seed_boundaries() return false;
    if !check_input_fixtures() return false;
    if !check_production_scene(instance, device, queue) return false;
    if !check_animation(instance, device, queue) return false;
    if !check_fixture_ordering(instance, device, queue) return false;
    if !check_fixture_texture(instance, device, queue) return false;
    if !check_production_cutout(instance, device, queue) return false;
    if !check_shader_overrides(instance, device, queue) return false;
    if !check_missing_assets(instance, device, queue) return false;
    return true;
}

check_seed_boundaries :: () -> bool {
    check(transparency_seed_from_ms(0) == TRANSPARENCY_FALLBACK_SEED,
          "a zero seed was not replaced by the fallback");
    check(transparency_seed_from_ms(0xFFFF_FFFF) == 0xFFFF_FFFF,
          "the largest u32 seed changed");
    check(transparency_seed_from_ms(0x1_0000_0000) == TRANSPARENCY_FALLBACK_SEED,
          "the 2^32 boundary did not wrap to the fallback");
    check(transparency_seed_from_ms(0x1_0000_0001) == 1,
          "the value after 2^32 did not wrap to 1");
    return true;
}

check_input_fixtures :: () -> bool {
    input: Transparency_Input;
    defer array_free(input.events);

    camera: ogpu.Camera;
    defer ogpu.deinit_camera(*camera);
    ogpu.init_camera(*camera, .{ aspect = 1, fov_degrees = 35 });
    ogpu.set_position(*camera.transform, .{ 0, 0, 7 });
    orbit: ogpu.Orbit;
    ogpu.init_orbit(*orbit, *camera);

    // A right press must not claim the gesture; a following left press then orbits.
    right_down := support.Pointer_Event.{
        kind = .DOWN, source = .MOUSE, x = 10, y = 10, buttons = support.POINTER_RIGHT,
        button = 2,
    };
    transparency_pointer_event(*input, *orbit, right_down, 100, true);
    check(!input.drag.active && input.button == 0, "a right press started a gesture");

    left_down := support.Pointer_Event.{
        kind = .DOWN, source = .MOUSE, x = 10, y = 10, buttons = support.POINTER_LEFT,
        button = 0,
    };
    transparency_pointer_event(*input, *orbit, left_down, 100, true);
    check(input.drag.active && input.button == support.POINTER_LEFT,
          "the left press did not start a gesture");

    theta_before := orbit.delta_theta;
    left_move := support.Pointer_Event.{
        kind = .MOVE, source = .MOUSE, x = 40, y = 10, buttons = support.POINTER_LEFT,
    };
    transparency_pointer_event(*input, *orbit, left_move, 100, true);
    check(orbit.delta_theta != theta_before, "the primary drag did not rotate");

    // A release is consumed while dimensions are unavailable; a later move does not rotate.
    left_up := support.Pointer_Event.{
        kind = .UP, source = .MOUSE, x = 40, y = 10, buttons = 0, button = 0,
    };
    transparency_pointer_event(*input, *orbit, left_up, 1, false);
    check(!input.drag.active && input.button == 0,
          "a release during an unavailable extent was not consumed");

    theta_before = orbit.delta_theta;
    buttonless_move := support.Pointer_Event.{
        kind = .MOVE, source = .MOUSE, x = 90, y = 90, buttons = 0,
    };
    transparency_pointer_event(*input, *orbit, buttonless_move, 100, true);
    check(orbit.delta_theta == theta_before, "a buttonless move rotated after recovery");

    // Focus/capture loss clears the gesture.
    transparency_pointer_event(*input, *orbit, left_down, 100, true);
    transparency_clear_gesture(*input);
    check(!input.drag.active && input.button == 0, "focus loss did not clear the gesture");
    theta_before = orbit.delta_theta;
    transparency_pointer_event(*input, *orbit, left_move, 100, true);
    check(orbit.delta_theta == theta_before, "a move rotated after focus loss");

    // Shift + primary and middle both pan.
    transparency_pointer_event(*input, *orbit, left_down, 100, true);
    pan_before := orbit.pan_delta;
    shift_move := left_move;
    shift_move.shift = true;
    shift_move.x = 70;
    transparency_pointer_event(*input, *orbit, shift_move, 100, true);
    check(orbit.pan_delta != pan_before, "Shift + primary did not pan");

    middle_down := support.Pointer_Event.{
        kind = .DOWN, source = .MOUSE, x = 70, y = 10,
        buttons = support.POINTER_MIDDLE, button = 1,
    };
    transparency_pointer_event(*input, *orbit, left_up, 100, true);
    transparency_pointer_event(*input, *orbit, middle_down, 100, true);
    pan_before = orbit.pan_delta;
    middle_move := middle_down;
    middle_move.kind = .MOVE;
    middle_move.x = 100;
    transparency_pointer_event(*input, *orbit, middle_move, 100, true);
    check(orbit.pan_delta != pan_before, "the middle drag did not pan");

    // Wheel passes the browser-signed delta straight through; zero does nothing.
    transparency_clear_gesture(*input);
    radius_before := orbit.delta_radius;
    wheel := support.Pointer_Event.{
        kind = .WHEEL, source = .MOUSE, wheel_delta = 120,
    };
    transparency_pointer_event(*input, *orbit, wheel, 100, true);
    check(orbit.delta_radius > radius_before, "a positive wheel delta did not zoom out");
    radius_before = orbit.delta_radius;
    wheel.wheel_delta = -120;
    transparency_pointer_event(*input, *orbit, wheel, 100, true);
    check(orbit.delta_radius < radius_before, "a negative wheel delta did not zoom in");
    radius_before = orbit.delta_radius;
    wheel.wheel_delta = 0;
    transparency_pointer_event(*input, *orbit, wheel, 100, true);
    check(orbit.delta_radius == radius_before, "a zero wheel delta changed the radius");

    return true;
}

// --- Production scene -----------------------------------------------------------------------

TRANSPARENCY_SEED :: 0x1234_5678;

check_production_scene :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    client: Sort_Transparency;
    defer deinit(*client);
    if !check(init(*client, .{ device = device, queue = queue, format = .RGBA8Unorm },
                   320, 240, TRANSPARENCY_SEED), "production init failed") return false;

    check(shader_ok(*client.shader), "the production shader interface is wrong");

    tint := tint_bytes(TRANSPARENCY_TINT);
    value: [4] float;
    memcpy(*value[0], tint.data + 0, 4);
    memcpy(*value[1], tint.data + 4, 4);
    memcpy(*value[2], tint.data + 8, 4);
    memcpy(*value[3], tint.data + 12, 4);
    check(value[0] == 1.0 && abs(value[1] - 194.0 / 255.0) < 0.000001 &&
          abs(value[2] - 25.0 / 255.0) < 0.000001 && value[3] == 0.0,
          "the tint bytes do not match #ffc219");
    check(client.tint.byte_size == 16, "the tint buffer is not 16 bytes");

    check(client.geometry.vertex_count == 121 && client.geometry.index_count == 600,
          "the plane has % vertices and % indices", client.geometry.vertex_count,
          client.geometry.index_count);
    check(client.geometry.index_format == .Uint16, "the plane does not use u16 indices");
    check(client.geometry.primitive_kind == .PLANE, "the geometry is not marked as a plane");
    check(client.geometry.layouts.count == 3, "the plane has % attribute streams",
          client.geometry.layouts.count);

    expected_formats: [3] WGPUVertexFormat = .[.Float32x3, .Float32x3, .Float32x2];
    layout_ok := client.geometry.layouts.count == 3;
    for layout, index: client.geometry.layouts {
        if layout.attributes.count != 1 ||
           layout.attributes[0].location != cast(u32) index ||
           layout.attributes[0].format != expected_formats[index] layout_ok = false;
    }
    check(layout_ok, "the plane attribute locations, formats and streams are wrong");
    check(client.geometry.bounds.radius > 0 && client.geometry.bounds.radius < FLOAT32_INFINITY &&
          abs(client.geometry.bounds.center.x) < 0.001 &&
          abs(client.geometry.bounds.center.y) < 0.001 &&
          abs(client.geometry.bounds.center.z) < 0.001,
          "the plane bounds are not the centered standard sphere");

    check(client.texture.width == 512 && client.texture.height == 512,
          "the leaf texture is % x %", client.texture.width, client.texture.height);

    check(client.leaves.count == 50, "the scene has % leaves", client.leaves.count);

    shared_ok := true;
    for leaf: client.leaves {
        if leaf.mesh.geometry != *client.geometry return false;
        if leaf.mesh.shader != *client.shader return false;
        if leaf.mesh.bind_groups[0].native_group != client.group.native_group shared_ok = false;
        if !leaf.mesh.state.transparent || leaf.mesh.state.depth_write ||
           !leaf.mesh.state.depth_test || leaf.mesh.state.cull_mode != .None shared_ok = false;
    }
    check(shared_ok, "the leaves do not share geometry, shader, group or transparent state");

    // The first leaf must match the seeded sample order exactly.
    rng: u32 = TRANSPARENCY_SEED;
    x := (next_random(*rng) - 0.5) * 3.0;
    y := (next_random(*rng) - 0.5) * 6.0;
    z := (next_random(*rng) - 0.5) * 3.0;
    rotation_y := (next_random(*rng) - 0.5) * 6.28;
    rotation_z := (next_random(*rng) - 0.5) * 6.28;
    scale := 0.2 + next_random(*rng) * 0.5;
    speed := 0.2 + next_random(*rng) * 1.5;

    first := client.leaves[0];
    first_rotation := ogpu.get_euler(*first.mesh.transform);
    check(first.mesh.transform.position == .{ x, y, z } &&
          abs(first_rotation.y - rotation_y) < 0.000001 &&
          abs(first_rotation.z - rotation_z) < 0.000001 &&
          first.mesh.transform.scale.x == scale && first.speed == speed,
          "the seeded leaf sample differs from the source order");

    ranges_ok := true;
    for leaf: client.leaves {
        position := leaf.mesh.transform.position;
        rotation := ogpu.get_euler(*leaf.mesh.transform);
        if position.x < -1.5 || position.x > 1.5 || position.y < -3 || position.y > 3 ||
           position.z < -1.5 || position.z > 1.5 ranges_ok = false;
        if rotation.y < -3.14 || rotation.y > 3.14 ||
           rotation.z < -3.14 || rotation.z > 3.14 ranges_ok = false;
        if leaf.mesh.transform.scale.x < 0.2 || leaf.mesh.transform.scale.x > 0.7 ranges_ok = false;
        if leaf.speed < 0.2 || leaf.speed > 1.7 ranges_ok = false;
    }
    check(ranges_ok, "the seeded leaf ranges are wrong");

    target, target_ok := ogpu.create_offscreen_target(*client.renderer.gpu, .{
        width = 320, height = 240, format = .RGBA8Unorm, readback = true,
    });
    defer ogpu.destroy_offscreen_target(*target);
    if !check(target_ok, "production target failed") return false;

    passes := client.renderer.passes;
    submits := client.renderer.submits;
    presents := client.renderer.presents;

    uploads := client.renderer.per_draw.upload_calls;
    uploaded_bytes := client.renderer.per_draw.uploaded_bytes;

    status := update(*client, *target);
    check(status == .DRAWN, "the production frame did not draw");
    check(client.renderer.pipelines.misses == 1, "the first frame built % pipelines, expected 1",
          client.renderer.pipelines.misses);
    check(client.renderer.per_draw.upload_calls > uploads &&
          client.renderer.per_draw.uploaded_bytes > uploaded_bytes,
          "the first frame uploaded no per-draw matrices");
    check(client.renderer.passes == passes + 1 && client.renderer.submits == submits + 1 &&
          client.renderer.presents == presents,
          "an offscreen frame did not record one pass and submit without presenting");
    check(client.renderer.prepared.count == client.renderer.queue.count &&
          client.renderer.queue.count > 0 && client.renderer.queue.count <= 50,
          "the prepared queue does not match the visible queue");

    pixels := read_texture(instance, device, queue, target, 320, 240);
    defer array_free(pixels);

    check(pixel_is_white(pixels, 320, 5, 5), "the top-left corner is not white");
    check(pixel_is_white(pixels, 320, 315, 235), "the bottom-right corner is not white");

    non_white: s64;
    for y: 0..239 {
        for x: 0..319 {
            pixel := pixel_at(pixels, 320, cast(s32) x, cast(s32) y);
            if pixel[0] != 255 || pixel[1] != 255 || pixel[2] != 255 non_white += 1;
        }
    }
    check(non_white > 500, "the real asset frame shows only % non-white pixels", non_white);

    return true;
}

// --- Animation ------------------------------------------------------------------------------

check_animation :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    client: Sort_Transparency;
    defer deinit(*client);
    if !check(init(*client, .{ device = device, queue = queue, format = .RGBA8Unorm },
                   320, 240, TRANSPARENCY_SEED), "animation init failed") return false;

    target, target_ok := ogpu.create_offscreen_target(*client.renderer.gpu, .{
        width = 320, height = 240, format = .RGBA8Unorm,
    });
    defer ogpu.destroy_offscreen_target(*target);
    if !check(target_ok, "animation target failed") return false;

    // One exact update for the first leaf.
    first := client.leaves[0];
    position := first.mesh.transform.position;
    rotation := ogpu.get_euler(*first.mesh.transform);
    expected_y := position.y - 0.02 * first.speed;
    if expected_y < -3.0 expected_y += 6.0;

    root_before := ogpu.get_euler(*client.scene);
    check(update(*client, *target) == .DRAWN, "the animation frame failed");

    next_position := first.mesh.transform.position;
    next_rotation := ogpu.get_euler(*first.mesh.transform);
    root_after := ogpu.get_euler(*client.scene);
    check(next_position.x == position.x && next_position.z == position.z &&
          abs(next_position.y - expected_y) < 0.000001,
          "the leaf did not apply the reference fall");
    check(abs(next_rotation.y - (rotation.y + 0.05)) < 0.000001 &&
          abs(next_rotation.z - (rotation.z + 0.05)) < 0.000001,
          "the leaf did not apply the reference rotation");
    check(abs(root_after.y - (root_before.y + 0.015)) < 0.000001,
          "the root did not add 0.015 to Y");

    // Crossing -3 wraps by adding 6; landing exactly on -3 does not.
    leaf := client.leaves[0];
    crossing := leaf.mesh.transform.position;
    ogpu.set_position(*leaf.mesh.transform, .{ crossing.x, -3.1, crossing.z });
    check(update(*client, *target) == .DRAWN, "the crossing frame failed");
    check(leaf.mesh.transform.position.y > 2.0, "a leaf below -3 did not wrap");

    delta := 0.02 * leaf.speed;
    threshold_y := -3.0 + delta;
    ogpu.set_position(*leaf.mesh.transform, .{ crossing.x, threshold_y, crossing.z });
    check(update(*client, *target) == .DRAWN, "the threshold frame failed");
    landed := leaf.mesh.transform.position.y;
    expected_landed := threshold_y - delta;
    if expected_landed < -3.0 expected_landed += 6.0;
    check(landed == expected_landed, "the strict wrap threshold differs (% / %)", landed,
          expected_landed);

    // Frame the whole scene from farther away so every leaf is visible and indexed.
    ogpu.set_position(*client.camera.transform, .{ 0, 0, 14 });
    ogpu.init_orbit(*client.orbit, *client.camera);
    if !check(handle_resize(*client, 320, 240), "animation resize failed") return false;

    draws := client.renderer.draws;
    indexed := client.renderer.indexed_draws;
    pipeline_sets := client.renderer.pipeline_sets;
    bind_sets := client.renderer.bind_group_sets;
    vertex_sets := client.renderer.vertex_buffer_sets;
    index_sets := client.renderer.index_buffer_sets;

    check(update(*client, *target) == .DRAWN, "the framed frame failed");
    check(client.renderer.queue.count == 50 && client.renderer.prepared.count == 50,
          "the framed scene prepared % of 50 leaves", client.renderer.prepared.count);
    check(client.renderer.indexed_draws == indexed + 50 &&
          client.renderer.draws == draws + 50,
          "the framed scene did not issue 50 indexed draws");
    check(client.renderer.pipeline_sets == pipeline_sets + 1,
          "the framed pass set % pipelines", client.renderer.pipeline_sets - pipeline_sets);
    check(client.renderer.bind_group_sets == bind_sets + 2,
          "50 leaves set static groups % times", client.renderer.bind_group_sets - bind_sets);
    check(client.renderer.vertex_buffer_sets == vertex_sets + 3,
          "50 leaves set % vertex streams", client.renderer.vertex_buffer_sets - vertex_sets);
    check(client.renderer.index_buffer_sets == index_sets + 1,
          "50 leaves set the index buffer % times", client.renderer.index_buffer_sets - index_sets);

    // Frustum culling still applies to a leaf moved far outside the frame.
    edge := client.leaves[0];
    edge_position := edge.mesh.transform.position;
    ogpu.set_position(*edge.mesh.transform, .{ 100, edge_position.y, edge_position.z });
    check(update(*client, *target) == .DRAWN, "the culled frame failed");
    check(client.renderer.queue.count == 49, "an off-frustum leaf was not culled (% visible)",
          client.renderer.queue.count);
    ogpu.set_position(*edge.mesh.transform, edge_position);

    misses := client.renderer.pipelines.misses;
    geometry_handle := client.geometry.buffers[0];
    shader_id := client.shader.id;
    texture_handle := client.texture.native_texture;
    group_handle := client.group.native_group;
    target_handle := target.texture;

    check(update(*client, *target) == .DRAWN, "the repeated frame failed");
    check(client.renderer.pipelines.misses == misses, "a repeated frame rebuilt pipelines");
    check(update(*client, *target) == .DRAWN, "the resized frame failed");
    if !check(handle_resize(*client, 400, 300), "size-only resize failed") return false;
    check(update(*client, *target) == .DRAWN, "the size-only frame failed");

    check(client.geometry.buffers[0] == geometry_handle && client.shader.id == shader_id &&
          client.texture.native_texture == texture_handle &&
          client.group.native_group == group_handle && target.texture == target_handle,
          "a repeated frame or size-only resize replaced shared resources");
    check(client.renderer.pipelines.misses == misses,
          "a size-only resize rebuilt the pipeline");

    return true;
}

// --- Fixture shader and texture -------------------------------------------------------------

FIXTURE_SHADER :: #string WGSL
struct Uniforms {
    color: vec4f,
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var textureSampler: sampler;
@group(0) @binding(2) var tMap: texture_2d<f32>;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs(@location(0) position: vec3f, @location(2) uv: vec2f) -> VertexOutput {
    var out: VertexOutput;
    out.position = camera.projectionMatrix *
                   (camera.viewMatrix * (object.modelMatrix * vec4f(position, 1.0)));
    out.uv = uv;
    return out;
}

@fragment
fn fs(in: VertexOutput) -> @location(0) vec4f {
    let alpha = textureSample(tMap, textureSampler, in.uv).g;
    if (alpha < 0.01) {
        discard;
    }
    return vec4f(uniforms.color.rgb, alpha);
}
WGSL

Fixture_Resources :: struct {
    uniforms: ogpu.Uniform_Buffer;
    textureSampler: ogpu.Sampler;
    tMap: ogpu.Texture_View;
}

Fixture_Mesh :: struct {
    mesh: *ogpu.Mesh;
    color: ogpu.Uniform_Buffer;
    group: ogpu.Bind_Group;
}

Fixture :: struct {
    renderer: ogpu.Renderer;
    camera: ogpu.Camera;
    scene: ogpu.Transform;
    geometry: ogpu.Geometry;
    shader: ogpu.Shader;
    sampler: ogpu.Sampler;
    texture: ogpu.Texture;
    target: ogpu.Offscreen_Target;
    meshes: [..]Fixture_Mesh;
}

fixture_init :: (fixture: *Fixture, instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                 width, height: s32, pixels: [] u8, texture_width, texture_height: s32) -> bool {
    fixture.* = .{};
    if !ogpu.init_renderer(*fixture.renderer, .{
        device = device, queue = queue, format = .RGBA8Unorm, depth = true,
    }) return false;
    ogpu.renderer_set_clear_color(*fixture.renderer, .{ r = 1, g = 1, b = 1, a = 1 });

    ogpu.init_camera(*fixture.camera, .{ aspect = 1, fov_degrees = 35, near = 0.1, far = 100 });
    ogpu.set_position(*fixture.camera.transform, .{ 0, 0, 7 });
    ogpu.look_at(*fixture.camera, .{});
    ogpu.init_transform(*fixture.scene);

    success: bool;
    fixture.geometry, success = ogpu.create_plane(*fixture.renderer.gpu, .{
        width = 1, depth = 1, subdivisions_width = 1, subdivisions_depth = 1,
    });
    if !success return false;

    if !ogpu.init_shader(*fixture.shader, *fixture.renderer.gpu, .{
        label = "fixture-shader",
        code = FIXTURE_SHADER,
        layouts = *fixture.renderer.engine_layouts,
        cache = *fixture.renderer.layout_cache,
    }) return false;

    fixture.texture, success = ogpu.create_texture_rgba8(*fixture.renderer.gpu, texture_width,
                                                         texture_height, pixels,
                                                         "fixture-texture");
    if !success return false;

    fixture.sampler, success = ogpu.create_sampler(*fixture.renderer.gpu, "fixture-sampler",
                                                   .Linear, .Linear);
    if !success return false;

    fixture.target, success = ogpu.create_offscreen_target(*fixture.renderer.gpu, .{
        width = width, height = height, format = .RGBA8Unorm, readback = true,
    });
    if !success return false;

    return true;
}

fixture_add :: (fixture: *Fixture, label: string, color: ogpu.Vec3, position: ogpu.Vec3,
                scale: float, render_order: s32, transparent := true,
                depth_write := false, geometry: *ogpu.Geometry = null) -> bool {
    use_geometry: *ogpu.Geometry = *fixture.geometry;
    if geometry use_geometry = geometry;

    mesh, mesh_ok := ogpu.create_mesh(.{
        label = label,
        geometry = use_geometry,
        shader = *fixture.shader,
        state = .{
            transparent = transparent,
            depth_write = depth_write,
            depth_test = true,
            cull_mode = .None,
        },
        render_order = render_order,
    });
    if !mesh_ok return false;

    color_uniform, uniform_ok := ogpu.create_uniform_buffer(*fixture.renderer.gpu, 16);
    if !uniform_ok {
        ogpu.destroy_mesh(mesh);
        return false;
    }

    color_bytes: [16] u8;
    memcpy(color_bytes.data + 0, *color.x, 4);
    memcpy(color_bytes.data + 4, *color.y, 4);
    memcpy(color_bytes.data + 8, *color.z, 4);
    one := 1.0;
    memcpy(color_bytes.data + 12, *one, 4);
    if !ogpu.write_uniform_buffer(*fixture.renderer.gpu, *color_uniform, color_bytes) {
        ogpu.destroy_uniform_buffer(*color_uniform);
        ogpu.destroy_mesh(mesh);
        return false;
    }

    group, group_ok := ogpu.create_bind_group(*fixture.shader, 0, Fixture_Resources.{
        uniforms = color_uniform,
        textureSampler = fixture.sampler,
        tMap = fixture.texture.view,
    });
    if !group_ok {
        ogpu.destroy_uniform_buffer(*color_uniform);
        ogpu.destroy_mesh(mesh);
        return false;
    }

    mesh.bind_groups[0] = group;
    ogpu.set_position(*mesh.transform, position);
    ogpu.set_rotation(*mesh.transform, ogpu.Euler_Angles.{ -PI / 2, 0, 0 });
    ogpu.set_scale(*mesh.transform, .{ scale, scale, scale });

    if !ogpu.set_parent(*mesh.transform, *fixture.scene) {
        ogpu.destroy_bind_group(*group);
        ogpu.destroy_uniform_buffer(*color_uniform);
        ogpu.destroy_mesh(mesh);
        return false;
    }

    array_add(*fixture.meshes, Fixture_Mesh.{ mesh = mesh, color = color_uniform, group = group });
    return true;
}

fixture_deinit :: (fixture: *Fixture) {
    for *entry: fixture.meshes {
        ogpu.destroy_bind_group(*entry.group);
        ogpu.destroy_mesh(entry.mesh);
        ogpu.destroy_uniform_buffer(*entry.color);
    }
    array_free(fixture.meshes);
    ogpu.destroy_offscreen_target(*fixture.target);
    ogpu.destroy_texture(*fixture.texture);
    ogpu.destroy_sampler(*fixture.sampler);
    ogpu.clear_pipeline_registry(*fixture.renderer.pipelines);
    ogpu.destroy_shader(*fixture.shader);
    ogpu.destroy_geometry(*fixture.geometry);
    ogpu.deinit_transform(*fixture.scene);
    ogpu.deinit_camera(*fixture.camera);
    ogpu.destroy_renderer(*fixture.renderer);
    fixture.* = .{};
}

fixture_render :: (fixture: *Fixture) -> bool {
    return ogpu.renderer_render_scene(*fixture.renderer, *fixture.scene, *fixture.camera,
                                      *fixture.target) == .DRAWN;
}

// --- Ordering and compositing ---------------------------------------------------------------

ALPHA_128 :: 128;

check_fixture_ordering :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    texture := uniform_texture(2, ALPHA_128);
    defer array_free(texture);

    fixture: Fixture;
    defer fixture_deinit(*fixture);
    if !check(fixture_init(*fixture, instance, device, queue, 128, 128, texture, 2, 2),
              "ordering fixture init failed") return false;

    red := ogpu.Vec3.{ 1, 0, 0 };
    blue := ogpu.Vec3.{ 0, 0, 1 };

    if !check(fixture_add(*fixture, "near-red", red, .{ 0, 0, 0.5 }, 3.0, 0),
              "near leaf failed") return false;
    if !check(fixture_add(*fixture, "far-blue", blue, .{ 0, 0, -0.5 }, 3.0, 0),
              "far leaf failed") return false;

    if !check(fixture_render(*fixture), "the ordering frame failed") return false;

    near := fixture.meshes[0].mesh;
    far := fixture.meshes[1].mesh;
    check(fixture.renderer.queue.count == 2, "the fixture queued % leaves",
          fixture.renderer.queue.count);
    check(fixture.renderer.queue[0] == far && fixture.renderer.queue[1] == near,
          "transparent leaves are not far-to-near");

    pixels := read_texture(instance, device, queue, fixture.target, 128, 128);
    defer array_free(pixels);
    expected := composite(red, blue, ALPHA_128, ALPHA_128);
    check_pixel(pixels, 128, 64, 64, expected, "near-over-far composite");

    // Reverse the camera: the projected depth order flips, and so does the composite.
    ogpu.set_position(*fixture.camera.transform, .{ 0, 0, -7 });
    ogpu.look_at(*fixture.camera, .{});
    if !check(fixture_render(*fixture), "the reversed frame failed") return false;
    check(fixture.renderer.queue[0] == near && fixture.renderer.queue[1] == far,
          "the reversed transparent order is still near-first");

    array_free(pixels);
    pixels = read_texture(instance, device, queue, fixture.target, 128, 128);
    expected = composite(blue, red, ALPHA_128, ALPHA_128);
    check_pixel(pixels, 128, 64, 64, expected, "reversed composite");

    // render_order wins over projected depth: the near leaf draws first when it has the lower
    // render order, and depth writes are off so the far leaf still contributes.
    ogpu.set_position(*fixture.camera.transform, .{ 0, 0, 7 });
    ogpu.look_at(*fixture.camera, .{});
    near.render_order = -1;
    if !check(fixture_render(*fixture), "the forced-order frame failed") return false;
    check(fixture.renderer.queue[0] == near && fixture.renderer.queue[1] == far,
          "render_order did not take precedence over depth");

    array_free(pixels);
    pixels = read_texture(instance, device, queue, fixture.target, 128, 128);
    expected = composite(blue, red, ALPHA_128, ALPHA_128);
    check_pixel(pixels, 128, 64, 64, expected, "forced near-first composite");

    near.render_order = 0;

    // Equal depths keep traversal (creation) order.
    if !check(fixture_add(*fixture, "tie-first", red, .{ 0.6, 0, 0 }, 0.5, 0),
              "tie-first leaf failed") return false;
    if !check(fixture_add(*fixture, "tie-second", red, .{ -0.6, 0, 0 }, 0.5, 0),
              "tie-second leaf failed") return false;
    if !check(fixture_render(*fixture), "the tie frame failed") return false;

    tie_first := fixture.meshes[fixture.meshes.count - 2].mesh;
    tie_second := fixture.meshes[fixture.meshes.count - 1].mesh;
    tie_first_index: s64 = -1;
    tie_second_index: s64 = -1;
    for mesh, index: fixture.renderer.queue {
        if mesh == tie_first tie_first_index = index;
        if mesh == tie_second tie_second_index = index;
    }
    check(tie_first_index >= 0 && tie_second_index == tie_first_index + 1,
          "equal transparent depths did not keep insertion order");

    // A second geometry with the same layout forces a real geometry rebind; an opaque draw
    // between transparent ones forces conservative pipeline-switch invalidation.
    second_geometry, second_ok := ogpu.create_plane(*fixture.renderer.gpu, .{
        width = 1, depth = 1, subdivisions_width = 1, subdivisions_depth = 1,
    });
    defer ogpu.destroy_geometry(*second_geometry);
    if !check(second_ok, "second geometry failed") return false;

    // An opaque leaf in front writes depth and hides a transparent leaf behind it.
    if !check(fixture_add(*fixture, "opaque-green", .{ 0, 1, 0 }, .{ 0, 0, 1.5 }, 4.0, 0,
                         transparent = false, depth_write = true),
              "opaque leaf failed") return false;
    if !check(fixture_add(*fixture, "hidden-blue", blue, .{ 0, 0, 0 }, 1.0, 0,
                         geometry = *second_geometry),
              "hidden leaf failed") return false;

    pipeline_sets := fixture.renderer.pipeline_sets;
    bind_sets := fixture.renderer.bind_group_sets;
    vertex_sets := fixture.renderer.vertex_buffer_sets;
    index_sets := fixture.renderer.index_buffer_sets;

    if !check(fixture_render(*fixture), "the depth frame failed") return false;

    check(fixture.renderer.pipeline_sets > pipeline_sets,
          "the mixed sequence did not switch pipelines");
    check(fixture.renderer.bind_group_sets > bind_sets,
          "the mixed sequence did not rebind static groups");
    check(fixture.renderer.vertex_buffer_sets > vertex_sets,
          "the mixed sequence did not rebind vertex streams");
    check(fixture.renderer.index_buffer_sets > index_sets,
          "the mixed sequence did not rebind the index buffer");

    array_free(pixels);
    pixels = read_texture(instance, device, queue, fixture.target, 128, 128);
    check_pixel(pixels, 128, 64, 64, s32.[0, 255, 0, 128], "opaque depth mask");

    return true;
}

check_fixture_texture :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    // Top texture row green 255, bottom row 0: the v=0 row lands at the bottom after the plane's
    // -90 degree X rotation, so orientation is observable.
    orientation := texture_rows(4, 4, 255, 0);
    defer array_free(orientation);

    fixture: Fixture;
    defer fixture_deinit(*fixture);
    if !check(fixture_init(*fixture, instance, device, queue, 128, 128, orientation, 4, 4),
              "orientation fixture failed") return false;

    blue := ogpu.Vec3.{ 0, 0, 1 };
    if !check(fixture_add(*fixture, "leaf", blue, .{}, 4.0, 0), "orientation leaf failed") return false;
    if !check(fixture_render(*fixture), "the orientation frame failed") return false;

    pixels := read_texture(instance, device, queue, fixture.target, 128, 128);
    defer array_free(pixels);
    bottom := pixel_at(pixels, 128, 64, 100);
    _ := pixel_at(pixels, 128, 64, 28);
    check(close_u8(bottom[2], 255, 2) && close_u8(bottom[0], 0, 2),
          "the tinted bottom half is missing (%, %, %)", bottom[0], bottom[1], bottom[2]);
    check(pixel_is_white(pixels, 128, 64, 28), "the cut-out top half is not white");

    // A 0 -> 255 gradient interpolates at the centre; nearest would show either cut-out white or
    // full blue instead of the halfway mix.
    gradient := texture_gradient(2, 1);
    defer array_free(gradient);

    fixture2: Fixture;
    defer fixture_deinit(*fixture2);
    if !check(fixture_init(*fixture2, instance, device, queue, 128, 128, gradient, 2, 1),
              "gradient fixture failed") return false;
    if !check(fixture_add(*fixture2, "leaf", blue, .{}, 4.0, 0), "gradient leaf failed") return false;
    if !check(fixture_render(*fixture2), "the gradient frame failed") return false;

    pixels2 := read_texture(instance, device, queue, fixture2.target, 128, 128);
    defer array_free(pixels2);
    centre := pixel_at(pixels2, 128, 64, 64);
    check(!pixel_is_white(pixels2, 128, 64, 64) && centre[2] > 200 && centre[0] > 80 &&
          centre[0] < 180, "linear interpolation did not produce a halfway blend (%, %, %)",
          centre[0], centre[1], centre[2]);

    // Below the 0.01 alpha cutout on the left, above it on the right.
    cutout := texture_gradient(2, 1);
    defer array_free(cutout);
    cutout[0 * 4 + 1] = 2;
    cutout[1 * 4 + 1] = 4;

    fixture3: Fixture;
    defer fixture_deinit(*fixture3);
    if !check(fixture_init(*fixture3, instance, device, queue, 128, 128, cutout, 2, 1),
              "cutout fixture failed") return false;
    if !check(fixture_add(*fixture3, "leaf", blue, .{}, 4.0, 0), "cutout leaf failed") return false;
    if !check(fixture_render(*fixture3), "the cutout frame failed") return false;

    pixels3 := read_texture(instance, device, queue, fixture3.target, 128, 128);
    defer array_free(pixels3);
    check(pixel_is_white(pixels3, 128, 20, 64), "an alpha below 0.01 was not discarded");
    right := pixel_at(pixels3, 128, 108, 64);
    check(!(right[0] == 255 && right[1] == 255 && right[2] == 255),
          "an alpha above 0.01 was discarded");

    return true;
}

check_production_cutout :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    // Left texel alpha 0 (cut out), right texel 255 (kept), sampled by the shipped shader.
    pixels: [8] u8;
    pixels[4 + 1] = 255;
    pixels[4 + 3] = 255;
    pixels[7] = 255;

    client: Sort_Transparency;
    defer deinit(*client);
    if !check(init(*client, .{ device = device, queue = queue, format = .RGBA8Unorm },
                   128, 128, TRANSPARENCY_SEED, image_pixels = pixels, image_width = 2,
                   image_height = 1), "production cutout init failed") return false;

    for *leaf, index: client.leaves {
        leaf.mesh.transform.visible = index == 0;
        if index == 0 {
            ogpu.set_position(*leaf.mesh.transform, .{});
            ogpu.set_rotation(*leaf.mesh.transform, .{ -PI / 2, 0, 0 });
            ogpu.set_scale(*leaf.mesh.transform, .{ 4, 4, 4 });
        }
    }

    target, target_ok := ogpu.create_offscreen_target(*client.renderer.gpu, .{
        width = 128, height = 128, format = .RGBA8Unorm, readback = true,
    });
    defer ogpu.destroy_offscreen_target(*target);
    if !check(target_ok, "production cutout target failed") return false;

    if !check(update(*client, *target) == .DRAWN, "the production cutout frame failed") return false;
    check(client.renderer.queue.count == 1, "the cutout frame queued % leaves",
          client.renderer.queue.count);

    readback := read_texture(instance, device, queue, target, 128, 128);
    defer array_free(readback);
    check(pixel_is_white(readback, 128, 20, 64),
          "the production shader did not discard the transparent texel");
    right := pixel_at(readback, 128, 108, 64);
    check(!(right[0] == 255 && right[1] == 255 && right[2] == 255),
          "the production shader discarded the kept texel");
    check(right[3] > 0, "the kept texel has zero alpha");

    return true;
}

// Valid WGSL overrides with an incompatible interface: one moves tMap, one renames the uniform
// field. Both must be rejected during initialization.
OVERRIDE_BINDING_SHADER :: #string WGSL
struct Uniforms { color: vec3f }
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var textureSampler: sampler;
@group(0) @binding(4) var tMap: texture_2d<f32>;
struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}
@vertex
fn vs(@location(0) position: vec3f, @location(2) uv: vec2f) -> VertexOutput {
    var out: VertexOutput;
    out.position = camera.projectionMatrix *
                   (camera.viewMatrix * (object.modelMatrix * vec4f(position, 1.0)));
    out.uv = uv;
    return out;
}
@fragment
fn fs(in: VertexOutput) -> @location(0) vec4f {
    return vec4f(uniforms.color, textureSample(tMap, textureSampler, in.uv).g);
}
WGSL

OVERRIDE_NAME_SHADER :: #string WGSL
struct Uniforms { tint: vec3f }
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var textureSampler: sampler;
@group(0) @binding(2) var tMap: texture_2d<f32>;
struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}
@vertex
fn vs(@location(0) position: vec3f, @location(2) uv: vec2f) -> VertexOutput {
    var out: VertexOutput;
    out.position = camera.projectionMatrix *
                   (camera.viewMatrix * (object.modelMatrix * vec4f(position, 1.0)));
    out.uv = uv;
    return out;
}
@fragment
fn fs(in: VertexOutput) -> @location(0) vec4f {
    return vec4f(uniforms.tint, textureSample(tMap, textureSampler, in.uv).g);
}
WGSL

check_shader_overrides :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    moved: Sort_Transparency;
    defer deinit(*moved);
    check(!init(*moved, .{ device = device, queue = queue, format = .RGBA8Unorm }, 128, 128, 1,
                shader_source = OVERRIDE_BINDING_SHADER),
          "a shader with tMap at binding 4 initialized");

    renamed: Sort_Transparency;
    defer deinit(*renamed);
    check(!init(*renamed, .{ device = device, queue = queue, format = .RGBA8Unorm }, 128, 128, 1,
                shader_source = OVERRIDE_NAME_SHADER),
          "a shader with a renamed colour field initialized");

    return true;
}

check_missing_assets :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    bad_shader: Sort_Transparency;
    defer deinit(*bad_shader);
    check(!init(*bad_shader, .{ device = device, queue = queue, format = .RGBA8Unorm },
               128, 128, 1, shader_path = "assets/ogpu/sorttransparency/missing.wgsl"),
          "a missing shader initialized");

    bad_image: Sort_Transparency;
    defer deinit(*bad_image);
    check(!init(*bad_image, .{ device = device, queue = queue, format = .RGBA8Unorm },
               128, 128, 1, image_path = "assets/ogpu/sorttransparency/missing.jpg"),
          "a missing image initialized");

    return true;
}

// --- Helpers -------------------------------------------------------------------------------

read_texture :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                 target: ogpu.Offscreen_Target, width, height: s32) -> [] u8 {
    return webgpu_read_texture(instance, device, queue, target.texture, width, height);
}

pixel_at :: (pixels: [] u8, width, x, y: s32) -> *u8 {
    return pixels.data + (y * width + x) * 4;
}

pixel_is_white :: (pixels: [] u8, width, x, y: s32) -> bool {
    pixel := pixel_at(pixels, width, x, y);
    return close_u8(pixel[0], 255, 2) && close_u8(pixel[1], 255, 2) && close_u8(pixel[2], 255, 2);
}

close_u8 :: (actual: u8, expected: s32, tolerance: s32) -> bool {
    return abs(cast(s32) actual - expected) <= tolerance;
}

check_pixel :: (pixels: [] u8, width, x, y: s32, expected: [4] s32, name: string) {
    pixel := pixel_at(pixels, width, x, y);
    for channel: 0..3 {
        check(close_u8(pixel[channel], expected[channel], 3), "%[%] is %, expected %", name,
              channel, pixel[channel], expected[channel]);
    }
}

// Straight-alpha "over" compositing, including the alpha channel's src-alpha rule.
composite :: (near, far: ogpu.Vec3, near_alpha_255, far_alpha_255: u32) -> [4] s32 {
    fa := cast(float) far_alpha_255 / 255.0;
    na := cast(float) near_alpha_255 / 255.0;

    far_rgb: [4] float;
    far_rgb[0] = far.x * fa + 1.0 * (1.0 - fa);
    far_rgb[1] = far.y * fa + 1.0 * (1.0 - fa);
    far_rgb[2] = far.z * fa + 1.0 * (1.0 - fa);
    far_rgb[3] = fa * fa + 1.0 * (1.0 - fa);

    result: [4] s32;
    result[0] = to_u8(near.x * na + far_rgb[0] * (1.0 - na));
    result[1] = to_u8(near.y * na + far_rgb[1] * (1.0 - na));
    result[2] = to_u8(near.z * na + far_rgb[2] * (1.0 - na));
    result[3] = to_u8(na * na + far_rgb[3] * (1.0 - na));
    return result;
}

to_u8 :: (value: float) -> s32 {
    return cast(s32) (min(1.0, max(0.0, value)) * 255.0 + 0.5);
}

uniform_texture :: (size, alpha: u32) -> pixels: [] u8 {
    pixels = alloc_pixels(cast(s32) size * cast(s32) size);
    for index: 0..cast(s64) size * cast(s64) size - 1 {
        pixels[index * 4 + 0] = 0;
        pixels[index * 4 + 1] = cast(u8) alpha;
        pixels[index * 4 + 2] = 0;
        pixels[index * 4 + 3] = 255;
    }
}

texture_rows :: (width, height: s32, top_alpha, bottom_alpha: u8) -> pixels: [] u8 {
    pixels = alloc_pixels(width * height);
    for y: 0..height - 1 {
        for x: 0..width - 1 {
            index := ((cast(s64) y * width + x) * 4);
            pixels[index + 1] = ifx y < height / 2 then top_alpha else bottom_alpha;
            pixels[index + 3] = 255;
        }
    }
}

texture_gradient :: (width, height: s32) -> pixels: [] u8 {
    pixels = alloc_pixels(width * height);
    for y: 0..height - 1 {
        for x: 0..width - 1 {
            index := (cast(s64) y * width + x) * 4;
            alpha := ifx width > 1 then cast(u8) ((x * 255) / (width - 1)) else 255;
            pixels[index + 1] = alpha;
            pixels[index + 3] = 255;
        }
    }
}

alloc_pixels :: (count: s32) -> [] u8 {
    data := cast(*u8) alloc(cast(s64) count * 4);
    return .{ cast(s64) count * 4, data };
}
