#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "Math";
String :: #import "String";
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";
support :: #import "Example_Support";
#load "raycasting.jai";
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
    print("ogpu raycasting smoke memory: % allocations, % bytes leaked\n", count, bytes);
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
    print("ogpu raycasting smoke: % checks, % failed\n", checks, failures);
    return ok && failures == 0;
}

run_checks :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    client: Raycasting;
    defer deinit(*client);
    if !check(init(*client, .{ device = device, queue = queue, format = .RGBA8Unorm },
                   320, 240), "client init failed") return false;

    check_structure(*client);
    check_bounds_cases(*client);
    if !check_bounds_fixtures(instance, device, *client) return false;
    if !check_query_regressions(instance, device, *client) return false;
    check_shader_variants(instance, device, *client);
    check_input(*client);
    if !check_frames(instance, device, queue, *client) return false;
    return check_lifetime(instance, device, queue, *client);
}

check_structure :: (client: *Raycasting) {
    quad := client.objects[0].geometry;
    check(quad.vertex_count == 4 && quad.index_count == 6 && quad.buffers.count == 3 &&
          quad.primitive_kind == .QUAD, "quad geometry differs");
    check(quad.bounds.min.z == 0.0 && quad.bounds.max.z == 0.0 &&
          quad.bounds.center == .{ 0, 0, 0 } && abs(quad.bounds.radius - sqrt(2.0)) < 0.0001,
          "quad bounds are not flat at z = 0");
    check(!quad.raycast_as_sphere, "the quad uses sphere bounds");
    check(client.objects[1].geometry.raycast_as_sphere, "the sphere does not use sphere bounds");
    check(!client.objects[2].geometry.raycast_as_sphere, "the cube uses sphere bounds");
    check(client.objects[1].geometry.vertex_count == (24 + 1) * (12 + 1),
          "sphere geometry differs");
    check(client.objects[2].geometry.vertex_count == 24 &&
          client.objects[2].geometry.index_count == 36, "cube geometry differs");

    check(client.shader.bindings.count == 1 && client.shader.bindings[0].name == "uniforms" &&
          client.shader.bindings[0].group == 0 && client.shader.bindings[0].binding == 0 &&
          client.shader.bindings[0].min_size == 4,
          "the shader does not bind the four-byte uniforms record");
    check(shader_uniforms_ok(*client.shader), "the uniforms record is not { uHit: f32 } at 0");

    input := shader_input(*client.shader, 0);
    check(input.location == 0 && input.format == .Float32x3, "quad position format differs");
    input = shader_input(*client.shader, 1);
    check(input.location == 1 && input.format == .Float32x3, "quad normal format differs");
    input = shader_input(*client.shader, 2);
    check(input.location == 2 && input.format == .Float32x2, "quad uv format differs");

    for *object: client.objects {
        check(object.group.native_group != null && object.hit_uniform.buffer != null &&
              object.mesh.bind_groups[0].native_group == object.group.native_group,
              "mesh '%' does not own stable group resources", object.mesh.label);
        check(object.queued == 0.0, "mesh '%' did not start clear", object.mesh.label);
    }
}

shader_input :: (shader: ogpu.Shader, location: u32) -> tgpu.WGSL_Vertex_Input {
    for index: 0..shader.reflection.vertex_input_count - 1 {
        input := shader.reflection.vertex_inputs[index];
        if input.location == location return input;
    }
    return .{};
}

check_bounds_cases :: (client: *Raycasting) {
    ogpu.update_matrix_world(*client.scene, true);

    hits: [..]ogpu.Bounds_Hit;
    defer array_free(hits);

    // Downward ray through all three volumes, nearest first.
    ray := ogpu.Ray.{ origin = .{ 0, 5, 0 }, direction = .{ 0, -1, 0 } };
    check(ogpu.intersect_bounds(ray, client.mesh_ptrs, *hits), "downward query failed");
    check(hits.count == 3, "downward query returned % hits", hits.count);
    if hits.count == 3 {
        check(hits[0].mesh == *client.objects[0].mesh && hits[1].mesh == *client.objects[1].mesh &&
              hits[2].mesh == *client.objects[2].mesh, "downward hit order differs");
        // The y-axis ray lies in the quad's plane, so it enters at the quad's top edge.
        check_close(hits[0].distance, 3.2, 0.0001, "quad distance");
        check_close(hits[1].distance, 4.5, 0.0001, "sphere distance");
        check_close(hits[2].distance, 5.8, 0.0001, "cube distance");
        check_vec3(hits[0].point, .{ 0, 1.8, 0 }, "quad world point");
        check_vec3(hits[1].point, .{ 0, 0.5, 0 }, "sphere world point");
        check_vec3(hits[2].point, .{ 0, -0.8, 0 }, "cube world point");
        check_vec3(hits[0].local_point, .{ 0, 1, 0 }, "quad local point");
        check_vec3(hits[1].local_point, .{ 0, 1, 0 }, "sphere local point");
        check_vec3(hits[2].local_point, .{ 0, 0.5, 0 }, "cube local point");
    }

    // The output slice is cleared by a miss after a hit.
    miss := ogpu.Ray.{ origin = .{ 10, 5, 0 }, direction = .{ 0, -1, 0 } };
    check(ogpu.intersect_bounds(miss, client.mesh_ptrs, *hits), "miss query failed");
    check(hits.count == 0, "a miss kept % stale hits", hits.count);

    // A perpendicular quad hit through the plane centre.
    perpendicular := ogpu.Ray.{ origin = .{ 0, 1.3, 5 }, direction = .{ 0, 0, -1 } };
    check(ogpu.intersect_bounds(perpendicular, client.mesh_ptrs, *hits) && hits.count == 1 &&
          hits[0].mesh == *client.objects[0].mesh, "the perpendicular quad ray missed");
    if hits.count == 1 {
        check_close(hits[0].distance, 5.0, 0.0001, "perpendicular quad distance");
        check_vec3(hits[0].point, .{ 0, 1.3, 0 }, "perpendicular quad point");
    }

    // Quad: exact edge, parallel miss, origin inside the plane.
    quad_ray := ogpu.Ray.{ origin = .{ 0.5, 1.3, 5 }, direction = .{ 0, 0, -1 } };
    check(ogpu.intersect_bounds(quad_ray, client.mesh_ptrs, *hits) && hits.count == 1 &&
          hits[0].mesh == *client.objects[0].mesh, "quad edge ray missed");
    check_close(hits[0].distance, 5.0, 0.0001, "quad edge distance");

    parallel := ogpu.Ray.{ origin = .{ 0, 1.3, 5 }, direction = .{ 1, 0, 0 } };
    check(ogpu.intersect_bounds(parallel, client.mesh_ptrs, *hits) && hits.count == 0,
          "a parallel quad ray hit");

    inside_plane := ogpu.Ray.{ origin = .{ 0, 1.3, 0 }, direction = .{ 1, 0, 0 } };
    check(ogpu.intersect_bounds(inside_plane, client.mesh_ptrs, *hits) && hits.count == 1 &&
          hits[0].distance == 0.0, "an origin inside the plane did not return zero");

    // Sphere tangent and an AABB corner that misses the sphere.
    tangent := ogpu.Ray.{ origin = .{ 0.5, 0, 5 }, direction = .{ 0, 0, -1 } };
    check(ogpu.intersect_bounds(tangent, client.mesh_ptrs, *hits) && hits.count == 1 &&
          hits[0].mesh == *client.objects[1].mesh, "the sphere tangent missed");
    check_close(hits[0].distance, 5.0, 0.001, "sphere tangent distance");

    corner := ogpu.Ray.{ origin = .{ 0.4, 0.4, 5 }, direction = .{ 0, 0, -1 } };
    check(ogpu.intersect_bounds(corner, client.mesh_ptrs, *hits) && hits.count == 0,
          "a corner outside the sphere was reported as a hit");

    // Origin inside the cube.
    cube_inside := ogpu.Ray.{ origin = .{ 0, -1.3, 0 }, direction = .{ 1, 0, 0 } };
    check(ogpu.intersect_bounds(cube_inside, client.mesh_ptrs, *hits) && hits.count == 1 &&
          hits[0].mesh == *client.objects[2].mesh && hits[0].distance == 0.0,
          "an origin inside the cube did not return zero");

    // World-distance cutoffs, below and exactly at the perpendicular quad hit.
    check(ogpu.intersect_bounds(perpendicular, client.mesh_ptrs, *hits, 4.99) && hits.count == 0,
          "a cutoff below the nearest hit kept it");
    check(ogpu.intersect_bounds(perpendicular, client.mesh_ptrs, *hits, 5.0) && hits.count == 1 &&
          hits[0].mesh == *client.objects[0].mesh, "a cutoff at the hit dropped it");
}

// Equal-distance ties, mirrored parent scales, singular transforms and unavailable bounds.
check_bounds_fixtures :: (instance: WGPUInstance, device: WGPUDevice, client: *Raycasting) -> bool {
    twin_a, twin_b, rotated, singular, boundless: ogpu.Mesh;
    twin_geometry, rotated_geometry, boundless_geometry: ogpu.Geometry;
    parent: ogpu.Transform;

    defer {
        ogpu.deinit_mesh(*twin_a);
        ogpu.deinit_mesh(*twin_b);
        ogpu.deinit_mesh(*rotated);
        ogpu.deinit_mesh(*singular);
        ogpu.deinit_mesh(*boundless);
        ogpu.destroy_geometry(*twin_geometry);
        ogpu.destroy_geometry(*rotated_geometry);
        ogpu.destroy_geometry(*boundless_geometry);
        ogpu.deinit_transform(*parent);
    }

    twin_ok: bool;
    twin_geometry, twin_ok = ogpu.create_box(*client.renderer.gpu);
    if !check(twin_ok, "twin geometry failed") return false;

    if !check(ogpu.init_mesh(*twin_a, .{ label = "twin-a", geometry = *twin_geometry,
                                          shader = *client.shader }) &&
              ogpu.init_mesh(*twin_b, .{ label = "twin-b", geometry = *twin_geometry,
                                          shader = *client.shader }),
              "twin meshes failed") return false;
    ogpu.set_position(*twin_a.transform, .{ 0, -1.3, 0 });
    ogpu.set_position(*twin_b.transform, .{ 0, -1.3, 0 });
    ogpu.update_matrix_world(*twin_a.transform, true);
    ogpu.update_matrix_world(*twin_b.transform, true);

    hits: [..]ogpu.Bounds_Hit;
    defer array_free(hits);
    pair: [2]*ogpu.Mesh = .[*twin_a, *twin_b];
    ray := ogpu.Ray.{ origin = .{ 0, 5, 0 }, direction = .{ 0, -1, 0 } };

    check(ogpu.intersect_bounds(ray, pair, *hits) && hits.count == 2 &&
          hits[0].mesh == *twin_a && hits[1].mesh == *twin_b,
          "equal-distance hits did not preserve input order");
    if hits.count == 2 {
        check_close(hits[0].distance, hits[1].distance, 0.0001, "equal-distance hits differ");
    }

    // A mirrored, rotated parent with nonuniform scale.
    ogpu.init_transform(*parent);
    ogpu.set_position(*parent, .{ 1, 0, 0 });
    ogpu.set_rotation(*parent, .{ 0, PI * 0.5, 0 });
    ogpu.set_scale(*parent, .{ -2, 1, 0.5 });
    ogpu.update_matrix_world(*parent, true);

    rotated_ok: bool;
    rotated_geometry, rotated_ok = ogpu.create_box(*client.renderer.gpu);
    if !check(rotated_ok, "rotated geometry failed") return false;

    if !check(ogpu.init_mesh(*rotated, .{ label = "rotated", geometry = *rotated_geometry,
                                           shader = *client.shader }), "rotated mesh failed") return false;
    if !check(ogpu.set_parent(*rotated.transform, *parent), "rotated parenting failed") return false;
    ogpu.update_matrix_world(*parent, true);

    rotated_ray := ogpu.Ray.{ origin = .{ 1, 0, 5 }, direction = .{ 0, 0, -1 } };
    one: [1]*ogpu.Mesh = .[*rotated];
    check(ogpu.intersect_bounds(rotated_ray, one, *hits) && hits.count == 1,
          "the mirrored rotated mesh missed");
    if hits.count == 1 {
        check_close(hits[0].distance, 4.0, 0.0001, "rotated world distance");
        check_vec3(hits[0].point, .{ 1, 0, 1 }, "rotated world point");
        check_vec3(hits[0].local_point, .{ 0.5, 0, 0 }, "rotated local point");
    }

    // A singular transform and geometry without CPU bounds are skipped.
    if !check(ogpu.init_mesh(*singular, .{ label = "singular", geometry = *rotated_geometry,
                                            shader = *client.shader }), "singular mesh failed") return false;
    ogpu.set_scale(*singular.transform, .{ 1, 0, 1 });
    ogpu.update_matrix_world(*singular.transform, true);
    singular_mesh: [1]*ogpu.Mesh = .[*singular];
    check(ogpu.intersect_bounds(rotated_ray, singular_mesh, *hits) && hits.count == 0,
          "a singular transform produced a hit");

    normals := float.[0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0];
    boundless_ok: bool;
    boundless_geometry, boundless_ok = ogpu.create_geometry(*client.renderer.gpu, .[
        .{ location = 1, format = .Float32x3, components = 3, data = float_bytes(normals) },
    ]);
    if !check(boundless_ok, "boundless geometry failed") return false;
    if !check(ogpu.init_mesh(*boundless, .{ label = "boundless", geometry = *boundless_geometry,
                                            shader = *client.shader }), "boundless mesh failed") return false;
    ogpu.update_matrix_world(*boundless.transform, true);
    boundless_mesh: [1]*ogpu.Mesh = .[*boundless];
    check(ogpu.intersect_bounds(rotated_ray, boundless_mesh, *hits) && hits.count == 0,
          "geometry without bounds produced a hit");

    return true;
}

// Direction-magnitude cutoffs, small/thin/distant bounds and failed-query output.
check_query_regressions :: (instance: WGPUInstance, device: WGPUDevice, client: *Raycasting) -> bool {
    box_mesh, small_mesh, quad_mesh, sphere_mesh: ogpu.Mesh;
    box_geometry, small_geometry, quad_geometry, sphere_geometry: ogpu.Geometry;

    defer {
        ogpu.deinit_mesh(*box_mesh);
        ogpu.deinit_mesh(*small_mesh);
        ogpu.deinit_mesh(*quad_mesh);
        ogpu.deinit_mesh(*sphere_mesh);
        ogpu.destroy_geometry(*box_geometry);
        ogpu.destroy_geometry(*small_geometry);
        ogpu.destroy_geometry(*quad_geometry);
        ogpu.destroy_geometry(*sphere_geometry);
    }

    box_ok, quad_ok, sphere_ok: bool;
    box_geometry, box_ok = ogpu.create_box(*client.renderer.gpu);
    quad_geometry, quad_ok = ogpu.create_quad(*client.renderer.gpu);
    sphere_geometry, sphere_ok = ogpu.create_sphere(*client.renderer.gpu);
    if !check(box_ok && quad_ok && sphere_ok, "query fixture geometry failed") return false;

    small_geometry, box_ok = ogpu.create_box(*client.renderer.gpu);
    if !check(box_ok, "small box geometry failed") return false;

    if !check(ogpu.init_mesh(*box_mesh, .{ label = "cutoff-box", geometry = *box_geometry,
                                            shader = *client.shader }) &&
              ogpu.init_mesh(*small_mesh, .{ label = "small-box", geometry = *small_geometry,
                                             shader = *client.shader }) &&
              ogpu.init_mesh(*quad_mesh, .{ label = "glancing-quad", geometry = *quad_geometry,
                                            shader = *client.shader }) &&
              ogpu.init_mesh(*sphere_mesh, .{ label = "distant-sphere", geometry = *sphere_geometry,
                                              shader = *client.shader }), "query fixture meshes failed") return false;

    ogpu.set_scale(*small_mesh.transform, .{ 1.0e-5, 1.0e-5, 1.0e-5 });
    ogpu.update_matrix_world(*box_mesh.transform, true);
    ogpu.update_matrix_world(*small_mesh.transform, true);
    ogpu.update_matrix_world(*quad_mesh.transform, true);
    ogpu.update_matrix_world(*sphere_mesh.transform, true);

    hits: [..]ogpu.Bounds_Hit;
    defer array_free(hits);
    one: [1]*ogpu.Mesh = .[*box_mesh];

    // The cutoff is a world distance: scaling the input direction changes nothing.
    directions: [3] ogpu.Vec3 = .[.{ 0, 0, -1 }, .{ 0, 0, -2 }, .{ 0, 0, -0.5 }];
    for direction: directions {
        ray := ogpu.Ray.{ origin = .{ 0, 0, 5 }, direction = direction };
        check(ogpu.intersect_bounds(ray, one, *hits, 3.0) && hits.count == 0,
              "a 3-unit cutoff kept a 4.5-unit hit");
        check(ogpu.intersect_bounds(ray, one, *hits, 4.49) && hits.count == 0,
              "a cutoff just below the hit kept it");
        check(ogpu.intersect_bounds(ray, one, *hits, 4.5) && hits.count == 1,
              "a cutoff exactly at the hit dropped it");
        if hits.count == 1 check_close(hits[0].distance, 4.5, 0.0001, "cutoff hit distance");
    }

    // A 1e-5 transform stays invertible.
    small_ray := ogpu.Ray.{ origin = .{ 0, 0, 5 }, direction = .{ 0, 0, -1 } };
    check(ogpu.intersect_bounds(small_ray, .[*small_mesh], *hits) && hits.count == 1,
          "a 1e-5-scaled cube missed");

    // A near-parallel quad crossing is not treated as a parallel slab.
    glanc: [1]*ogpu.Mesh = .[*quad_mesh];
    glancing := ogpu.Ray.{ origin = .{ -2, 0, -1.0e-12 }, direction = .{ 1, 0, 5.0e-13 } };
    check(ogpu.intersect_bounds(glancing, glanc, *hits) && hits.count == 1,
          "the glancing quad crossing missed");
    if hits.count == 1 {
        check_close(hits[0].distance, 2.0, 0.001, "glancing quad distance");
        check_vec3(hits[0].point, .{}, "glancing quad point");
    }

    // A distant sphere keeps the perpendicular offset instead of cancelling two large squares.
    distant := ogpu.Ray.{ origin = .{ 2, 0, 100_000 }, direction = .{ 0, 0, -1 } };
    check(ogpu.intersect_bounds(distant, .[*sphere_mesh], *hits) && hits.count == 0,
          "the distant offset sphere was a hit");

    // Invalid rays clear the caller's output.
    check(ogpu.intersect_bounds(small_ray, .[*small_mesh], *hits) && hits.count == 1,
          "prefill query failed");
    zero := ogpu.Ray.{ origin = .{}, direction = .{} };
    check(!ogpu.intersect_bounds(zero, .[*small_mesh], *hits), "a zero ray was accepted");
    check(hits.count == 0, "a failed query kept % stale hits", hits.count);

    return true;
}

// The reflected `uniforms` interface is validated by identity, not by filtered index.
check_shader_variants :: (instance: WGPUInstance, device: WGPUDevice, client: *Raycasting) {
    bytes, loaded := load_asset(RAYCAST_ASSET);
    defer array_free(bytes);
    if !check(loaded, "missing shader asset") return;

    source := replace_text(cast(string) bytes, "uHit", "other_field");
    defer free(source);

    variant: ogpu.Shader;
    defer ogpu.destroy_shader(*variant);
    if !check(ogpu.init_shader(*variant, *client.renderer.gpu, .{
        label = "renamed-uniform",
        code = source,
        layouts = *client.renderer.engine_layouts,
        cache = *client.renderer.layout_cache,
    }), "the renamed-field shader did not compile") return;

    check(!shader_uniforms_ok(*variant), "a renamed uHit field was accepted");
    check(shader_uniforms_ok(*client.shader), "the production shader interface was rejected");
}

replace_text :: (source, from, to: string) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    index: s64;
    while index < source.count {
        if index + from.count <= source.count && String.slice(source, index, from.count) == from {
            append(*builder, to);
            index += from.count;
            continue;
        }
        append(*builder, source[index]);
        index += 1;
    }

    return builder_to_string(*builder);
}

check_input :: (client: *Raycasting) {
    ndc_x, ndc_y, valid := cursor_ndc(160, 120, 320, 240);
    check(valid && ndc_x == 0.0 && ndc_y == 0.0, "the client centre did not map to NDC 0,0");
    ndc_x, ndc_y, valid = cursor_ndc(0, 0, 320, 240);
    check(valid && ndc_x == -1.0 && ndc_y == 1.0, "the client corner did not map to NDC -1,1");
    ndc_x, ndc_y, valid = cursor_ndc(80, 60, 160, 120);
    check(valid && ndc_x == 0.0 && ndc_y == 0.0, "a smaller client extent shifted the centre");
    _, _, valid = cursor_ndc(10, 10, 0, 240);
    check(!valid, "a zero extent produced NDC");

    input: Ray_Input;
    defer array_free(input.events);

    down := support.Pointer_Event.{ kind = .DOWN, source = .MOUSE, pointer_id = 1, x = 10, y = 10,
                                    buttons = support.POINTER_LEFT, button = 0 };
    ray_pointer_event(*input, *client.orbit, client, down, 240);
    check(client.has_cursor && client.pending_hover, "a press did not record hover");

    move := support.Pointer_Event.{ kind = .MOVE, source = .MOUSE, pointer_id = 1, x = 20, y = 10,
                                    buttons = support.POINTER_LEFT };
    ray_pointer_event(*input, *client.orbit, client, move, 240);
    check(client.cursor_x == 20, "hover while dragging did not track");

    up := support.Pointer_Event.{ kind = .UP, source = .MOUSE, pointer_id = 1, x = 20, y = 10,
                                  buttons = 0, button = 0 };
    ray_pointer_event(*input, *client.orbit, client, up, 240);
    check(client.has_cursor, "a release cleared hover");

    right_down := support.Pointer_Event.{ kind = .DOWN, source = .MOUSE, pointer_id = 1, x = 20,
                                          y = 10, buttons = support.POINTER_RIGHT, button = 2 };
    ray_pointer_event(*input, *client.orbit, client, right_down, 240);
    check(input.button == 0 || input.button == support.POINTER_LEFT,
          "a right press took the gesture");

    lost := support.Pointer_Event.{ kind = .LOST_CAPTURE, source = .MOUSE, pointer_id = 1 };
    ray_pointer_event(*input, *client.orbit, client, lost, 240);
    check(!client.has_cursor && client.pending_hover, "capture loss did not clear hover");

    // Pan (Shift + primary and middle) and wheel reach Orbit.
    client.pending_hover = false;
    input.drag.active = false;
    shift_down := support.Pointer_Event.{ kind = .DOWN, source = .MOUSE, pointer_id = 2, x = 0,
                                          y = 0, buttons = support.POINTER_MIDDLE, button = 1 };
    ray_pointer_event(*input, *client.orbit, client, shift_down, 240);
    pan_before := client.orbit.pan_delta;
    pan_move := support.Pointer_Event.{ kind = .MOVE, source = .MOUSE, pointer_id = 2, x = 10,
                                        y = 10, buttons = support.POINTER_MIDDLE };
    ray_pointer_event(*input, *client.orbit, client, pan_move, 240);
    check(client.orbit.pan_delta != pan_before, "middle drag did not pan");

    middle_up := support.Pointer_Event.{ kind = .UP, source = .MOUSE, pointer_id = 2, x = 10,
                                         y = 10, buttons = 0, button = 1 };
    ray_pointer_event(*input, *client.orbit, client, middle_up, 240);

    // Shift + primary pans instead of orbiting.
    shift_press := support.Pointer_Event.{ kind = .DOWN, source = .MOUSE, pointer_id = 3, x = 0,
                                           y = 0, buttons = support.POINTER_LEFT, button = 0,
                                           shift = true };
    ray_pointer_event(*input, *client.orbit, client, shift_press, 240);
    pan_before = client.orbit.pan_delta;
    rotate_before := client.orbit.delta_theta;
    shift_move := support.Pointer_Event.{ kind = .MOVE, source = .MOUSE, pointer_id = 3, x = 10,
                                          y = 5, buttons = support.POINTER_LEFT, shift = true };
    ray_pointer_event(*input, *client.orbit, client, shift_move, 240);
    check(client.orbit.pan_delta != pan_before && client.orbit.delta_theta == rotate_before,
          "Shift + primary did not pan");
    shift_up := support.Pointer_Event.{ kind = .UP, source = .MOUSE, pointer_id = 3, x = 10,
                                        y = 5, buttons = 0, button = 0, shift = true };
    ray_pointer_event(*input, *client.orbit, client, shift_up, 240);

    // An unrelated right release leaves the primary gesture intact.
    primary := support.Pointer_Event.{ kind = .DOWN, source = .MOUSE, pointer_id = 4, x = 0, y = 0,
                                       buttons = support.POINTER_LEFT, button = 0 };
    ray_pointer_event(*input, *client.orbit, client, primary, 240);
    unrelated_down := support.Pointer_Event.{ kind = .DOWN, source = .MOUSE, pointer_id = 4,
                                              x = 0, y = 0, buttons = support.POINTER_RIGHT,
                                              button = 2 };
    ray_pointer_event(*input, *client.orbit, client, unrelated_down, 240);
    unrelated_up := support.Pointer_Event.{ kind = .UP, source = .MOUSE, pointer_id = 4, x = 0,
                                            y = 0, buttons = support.POINTER_LEFT, button = 2 };
    ray_pointer_event(*input, *client.orbit, client, unrelated_up, 240);
    check(input.drag.active, "an unrelated right release ended the primary drag");
    rotate_before = client.orbit.delta_theta;
    orbit_move := support.Pointer_Event.{ kind = .MOVE, source = .MOUSE, pointer_id = 4, x = 10,
                                          y = 0, buttons = support.POINTER_LEFT };
    ray_pointer_event(*input, *client.orbit, client, orbit_move, 240);
    check(client.orbit.delta_theta != rotate_before, "the primary drag stopped orbiting");
    primary_up := support.Pointer_Event.{ kind = .UP, source = .MOUSE, pointer_id = 4, x = 10,
                                          y = 0, buttons = 0, button = 0 };
    ray_pointer_event(*input, *client.orbit, client, primary_up, 240);

    wheel := support.Pointer_Event.{ kind = .WHEEL, source = .MOUSE, wheel_delta = 30 };
    ray_pointer_event(*input, *client.orbit, client, wheel, 240);
    check(client.orbit.delta_radius != 1.0, "the wheel did not dolly");
}

check_frames :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                 client: *Raycasting) -> bool {
    // Input fixtures moved Orbit; restore the reference pose before the pixel probes.
    ogpu.set_position(*client.camera.transform, .{ 2, 1, 5 });
    ogpu.look_at(*client.camera, .{});
    ogpu.init_orbit(*client.orbit, *client.camera);

    target, target_ok := ogpu.create_offscreen_target(*client.renderer.gpu, .{ width = 320, height = 240 });
    if !check(target_ok, "offscreen target failed") return false;
    defer ogpu.destroy_offscreen_target(*target);

    passes := client.renderer.passes;
    submits := client.renderer.submits;
    writes := client.uniform_writes;
    check(update(client, *target) == .DRAWN, "clear frame failed");
    check(client.renderer.passes == passes + 1 && client.renderer.submits == submits + 1 &&
          client.renderer.presents == 0, "the offscreen frame counters differ");
    check(client.uniform_writes == writes, "a missing sample wrote hit uniforms");
    check(client.renderer.prepared.count == 3, "the frame did not prepare three draws");

    clear_pixels := webgpu_read_texture(instance, device, queue, target.texture, 320, 240);
    defer array_free(clear_pixels);
    check(is_white(pixel_at(clear_pixels, 320, 2, 2)), "background is not opaque white");

    // One camera/cursor pose against independent JS-math values: the NDC centre ray from
    // (2, 1, 5) reaches the unit sphere at distance sqrt(30) - 0.5.
    centre_ray := ogpu.cast_mouse_ray(*client.camera, 0.0, 0.0);
    hits: [..]ogpu.Bounds_Hit;
    defer array_free(hits);
    sphere_only: [1]*ogpu.Mesh = .[*client.objects[1].mesh];
    check(ogpu.intersect_bounds(centre_ray, sphere_only, *hits) && hits.count == 1,
          "the centre ray missed the sphere");
    if hits.count == 1 {
        check_close(hits[0].distance, 4.977226, 0.0005, "centre-ray sphere distance");
        check_vec3(hits[0].point, .{ 0.1825742, 0.0912871, 0.4564355 }, "centre-ray sphere point");
    }

    // Probe the quad above its centre so the sphere cannot occlude the sampled pixel.
    quad_pixel := project_to_pixel(client.camera, .{ 0, 1.6, 0 }, 320, 240);
    sphere_pixel := project_to_pixel(client.camera, .{}, 320, 240);
    cube_pixel := project_to_pixel(client.camera, .{ 0, -1.3, 0 }, 320, 240);

    miss_quad := pixel_at(clear_pixels, 320, quad_pixel[0], quad_pixel[1]);
    miss_sphere := pixel_at(clear_pixels, 320, sphere_pixel[0], sphere_pixel[1]);
    miss_cube := pixel_at(clear_pixels, 320, cube_pixel[0], cube_pixel[1]);
    check(is_cyan(miss_quad) && is_cyan(miss_sphere) && is_cyan(miss_cube),
          "the default meshes are not cyan");

    // Hit the quad; only its four-byte uniform changes.
    writes = client.uniform_writes;
    handle_move(client, cast(float) quad_pixel[0], cast(float) quad_pixel[1]);
    check(update(client, *target) == .DRAWN, "quad hit frame failed");
    check(client.uniform_writes == writes + 1, "the quad hit did not write exactly one flag");
    check(client.objects[0].is_hit && !client.objects[1].is_hit && !client.objects[2].is_hit,
          "the quad flag differs");

    hit_pixels := webgpu_read_texture(instance, device, queue, target.texture, 320, 240);
    defer array_free(hit_pixels);
    check(is_magenta(pixel_at(hit_pixels, 320, quad_pixel[0], quad_pixel[1])),
          "the quad did not shift toward magenta");
    check(is_cyan(pixel_at(hit_pixels, 320, sphere_pixel[0], sphere_pixel[1])),
          "the sphere lost its cyan colour");

    // The same sample again writes nothing.
    writes = client.uniform_writes;
    check(update(client, *target) == .DRAWN, "repeat frame failed");
    check(client.uniform_writes == writes, "an unchanged hit result wrote uniforms");

    // Moving to the sphere clears the quad and sets the sphere.
    writes = client.uniform_writes;
    handle_move(client, cast(float) sphere_pixel[0], cast(float) sphere_pixel[1]);
    check(update(client, *target) == .DRAWN, "sphere hit frame failed");
    check(client.uniform_writes == writes + 2, "the transition did not write two flags");
    check(!client.objects[0].is_hit && client.objects[1].is_hit, "the sphere transition differs");

    sphere_hit_pixels := webgpu_read_texture(instance, device, queue, target.texture, 320, 240);
    defer array_free(sphere_hit_pixels);
    check(is_magenta(pixel_at(sphere_hit_pixels, 320, sphere_pixel[0], sphere_pixel[1])),
          "the sphere did not shift toward magenta");
    check(is_cyan(pixel_at(sphere_hit_pixels, 320, quad_pixel[0], quad_pixel[1])),
          "the quad did not return to cyan");

    // Identical samples coalesce into no new query.
    queries := client.queries;
    check(!client.pending_hover, "a consumed sample stayed pending");
    handle_move(client, cast(float) sphere_pixel[0], cast(float) sphere_pixel[1]);
    check(!client.pending_hover, "an identical sample re-armed");
    check(update(client, *target) == .DRAWN && client.queries == queries,
          "an identical sample ran another query");

    // Leave clears once; re-entry re-arms.
    writes = client.uniform_writes;
    handle_leave(client);
    check(client.pending_hover, "leave did not arm a clearing draw");
    check(update(client, *target) == .DRAWN && client.uniform_writes == writes + 1,
          "leave did not clear the sphere flag");
    check(!client.pending_hover, "the clearing draw stayed pending");

    queries = client.queries;
    handle_move(client, cast(float) quad_pixel[0], cast(float) quad_pixel[1]);
    check(client.pending_hover, "re-entry did not arm a sample");
    check(update(client, *target) == .DRAWN && client.queries == queries + 1 &&
          client.objects[0].is_hit, "re-entry did not query");

    // A client-only extent change remaps a retained sample; invalid dimensions clear the cursor.
    handle_move(client, 160, 120);
    check(update(client, *target) == .DRAWN && !client.pending_hover, "client-size prefill failed");
    handle_client_size(client, 640, 480);
    check(client.pending_hover, "a client extent change did not remap the sample");
    check(update(client, *target) == .DRAWN && !client.pending_hover,
          "the remapped client sample was not consumed");
    handle_client_size(client, 640, 480);
    check(!client.pending_hover, "an unchanged client extent armed a sample");
    handle_client_size(client, 0, 0);
    check(!client.has_cursor && client.pending_hover, "invalid client dimensions kept the cursor");
    handle_client_size(client, 320, 240);

    // Both CPU flags are set for an overlapping downward ray with no GPU readback.
    overlap := ogpu.Ray.{ origin = .{ 0, 5, 0 }, direction = .{ 0, -1, 0 } };
    check(ogpu.intersect_bounds(overlap, client.mesh_ptrs, *hits) && hits.count == 3,
          "the overlapping ray did not hit all three bounds");

    // A failed uniform write fails the frame and keeps the sample pending for retry.
    handle_move(client, cast(float) cube_pixel[0], cast(float) cube_pixel[1]);
    saved_device := client.objects[2].hit_uniform.device;
    client.objects[2].hit_uniform.device = null;
    check(update(client, *target) == .FAILED, "a failed uniform write drew the frame");
    check(client.pending_hover, "a failed write cleared the pending sample");
    client.objects[2].hit_uniform.device = saved_device;
    writes = client.uniform_writes;
    check(update(client, *target) == .DRAWN, "the retry frame failed");
    check(client.objects[2].is_hit && client.uniform_writes == writes + 1,
          "the retry did not write the cube flag");
    retry_pixels := webgpu_read_texture(instance, device, queue, target.texture, 320, 240);
    defer array_free(retry_pixels);
    check(is_magenta(pixel_at(retry_pixels, 320, cube_pixel[0], cube_pixel[1])),
          "the cube did not shift toward magenta");
    check(is_cyan(pixel_at(retry_pixels, 320, quad_pixel[0], quad_pixel[1])),
          "the quad did not return to cyan");

    // An out-of-client sample is a miss and clears the previous flags.
    handle_move(client, -50, -50);
    check(update(client, *target) == .DRAWN, "out-of-client frame failed");
    check(!client.objects[0].is_hit && !client.objects[1].is_hit && !client.objects[2].is_hit,
          "an out-of-client sample did not clear the hits");

    // Drive an overlapping ray through the actual callback by moving all three bounds onto the
    // centre ray, then clear them again; every flag changes even if depth hides two meshes.
    for *object: client.objects {
        ogpu.set_position(*object.mesh.transform, .{});
        ogpu.set_scale(*object.mesh.transform, .{ 1, 1, 1 });
    }
    ogpu.update_matrix_world(*client.scene, true);

    writes = client.uniform_writes;
    handle_move(client, 160, 120);
    check(update(client, *target) == .DRAWN, "overlap callback frame failed");
    check(client.objects[0].is_hit && client.objects[1].is_hit && client.objects[2].is_hit,
          "the callback overlap did not set all three flags");
    check(client.uniform_writes == writes + 3, "the callback overlap did not write three flags");

    handle_move(client, -50, -50);
    check(update(client, *target) == .DRAWN, "overlap clearing frame failed");
    check(!client.objects[0].is_hit && !client.objects[1].is_hit && !client.objects[2].is_hit &&
          client.uniform_writes == writes + 6, "the callback overlap did not clear all three flags");

    restore_positions: [3] ogpu.Vec3 = .[.{ 0, 1.3, 0 }, .{}, .{ 0, -1.3, 0 }];
    restore_scales: [3] ogpu.Vec3 = .[.{ 0.5, 0.5, 0.5 }, .{ 0.5, 0.5, 0.5 }, .{ 1, 1, 1 }];
    for *object, index: client.objects {
        ogpu.set_position(*object.mesh.transform, restore_positions[index]);
        ogpu.set_scale(*object.mesh.transform, restore_scales[index]);
    }
    ogpu.update_matrix_world(*client.scene, true);
    handle_leave(client);
    check(update(client, *target) == .DRAWN, "scene restore frame failed");

    return true;
}

check_lifetime :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                   client: *Raycasting) -> bool {
    target, target_ok := ogpu.create_offscreen_target(*client.renderer.gpu, .{ width = 200, height = 120 });
    if !check(target_ok, "resize target failed") return false;
    defer ogpu.destroy_offscreen_target(*target);

    geometry_handles: [3]WGPUBuffer;
    for *object, index: client.objects geometry_handles[index] = object.geometry.index_buffer;

    handle_move(client, 160, 120);
    check(update(client, *target) == .DRAWN && !client.pending_hover,
          "retained-sample prefill failed");

    pipeline_misses := client.renderer.pipelines.misses;
    check(handle_resize(client, 200, 120), "resize failed");
    check(client.pending_hover, "a resize did not re-evaluate the retained sample");
    check(update(client, *target) == .DRAWN, "resized frame failed");
    check(client.renderer.pipelines.misses == pipeline_misses,
          "a same-format resize rebuilt a pipeline");
    check(client.renderer.depth_width == 200 && client.renderer.depth_height == 120,
          "resize used a stale depth attachment");

    for *object, index: client.objects {
        check(object.geometry.buffers[0] != null && object.geometry.index_buffer == geometry_handles[index] &&
              object.group.native_group != null && object.hit_uniform.buffer != null,
              "resize replaced scene resources");
    }

    // A fresh client with no cursor keeps every flag clear.
    idle: Raycasting;
    defer deinit(*idle);
    if !check(init(*idle, .{ device = device, queue = queue, format = .RGBA8Unorm }, 160, 120),
              "idle client init failed") return false;
    idle_target, idle_ok := ogpu.create_offscreen_target(*idle.renderer.gpu, .{ width = 160, height = 120 });
    defer ogpu.destroy_offscreen_target(*idle_target);
    if !check(idle_ok, "idle target failed") return false;
    check(update(*idle, *idle_target) == .DRAWN && idle.uniform_writes == 0,
          "a missing sample wrote uniforms");
    for *object: idle.objects check(!object.is_hit, "a missing sample set a hit flag");

    return true;
}

#scope_file

// Independent values generated from the JS matrix/ray math: quad, sphere and cube centres at the
// default pose, plus a mirrored parented fixture.

project_to_pixel :: (camera: ogpu.Camera, world: ogpu.Vec3, width, height: s32) -> [2] s32 {
    m := camera.projection_view_matrix.values;
    x := m[0] * world.x + m[4] * world.y + m[8] * world.z + m[12];
    y := m[1] * world.x + m[5] * world.y + m[9] * world.z + m[13];
    w := m[3] * world.x + m[7] * world.y + m[11] * world.z + m[15];

    if w == 0.0 return .[0, 0];

    return .[
        cast(s32) ((x / w * 0.5 + 0.5) * cast(float) width),
        cast(s32) ((0.5 - y / w * 0.5) * cast(float) height),
    ];
}

pixel_at :: (pixels: [] u8, width, x, y: s32) -> *u8 {
    return pixels.data + (y * width + x) * 4;
}

is_white :: (pixel: *u8) -> bool {
    return pixel[0] > 248 && pixel[1] > 248 && pixel[2] > 248;
}

is_cyan :: (pixel: *u8) -> bool {
    return cast(s32) pixel[2] > cast(s32) pixel[0] + 60;
}

is_magenta :: (pixel: *u8) -> bool {
    return cast(s32) pixel[0] > cast(s32) pixel[2] + 20 && cast(s32) pixel[0] > 120;
}

check_vec3 :: (actual, expected: ogpu.Vec3, message: string) -> bool {
    return check_close(actual.x, expected.x, 0.001, tprint("% x", message)) &&
           check_close(actual.y, expected.y, 0.001, tprint("% y", message)) &&
           check_close(actual.z, expected.z, 0.001, tprint("% z", message));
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

float_bytes :: (values: [] float) -> [] u8 {
    bytes: [] u8;
    bytes.data = cast(*u8) values.data;
    bytes.count = values.count * 4;
    return bytes;
}
