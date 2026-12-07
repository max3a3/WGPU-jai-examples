// A fixed nested fixture removes random visibility from lighting, fog and depth assertions.
check_lighting_fixture :: (graph: *Scene_Graph, target: *ogpu.Offscreen_Target,
                           instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    for *shape: graph.shapes {
        if !shape.mesh continue;
        shape.speed = 0;
        shape.mesh.manual_render = true;
        ogpu.set_rotation(*shape.mesh.transform, 0, 0, 0);
        ogpu.set_scale(*shape.mesh.transform, .{ 1, 1, 1 });
    }
    ogpu.set_position(*graph.camera.transform, .{ 0, 0, 7 });
    ogpu.look_at(*graph.camera, .{});
    ogpu.init_orbit(*graph.orbit, *graph.camera);
    root := graph.shapes[0].mesh;
    near_mesh := graph.shapes[1].mesh;
    far_mesh := graph.shapes[2].mesh;
    sphere := graph.shapes[3].mesh;
    meshes := *ogpu.Mesh.[near_mesh, far_mesh, sphere];
    for mesh: meshes {
        if !sgcheck(ogpu.set_parent(*mesh.transform, *root.transform), "fixed fixture parenting failed") return false;
        mesh.manual_render = false;
        ogpu.set_scale(*mesh.transform, .{ 4, 4, 4 });
    }
    near_mesh.geometry = *graph.box;
    near_mesh.render_order = -1;
    ogpu.set_position(*near_mesh.transform, .{ 0, 0, 1 });
    far_mesh.geometry = *graph.box;
    far_mesh.render_order = 1;
    ogpu.set_position(*far_mesh.transform, .{ 0, 0, -2 });
    sphere.geometry = *graph.sphere;
    ogpu.set_position(*sphere.transform, .{ -1.5, 0, 0 });
    sgcheck(update(graph, target) == .DRAWN && graph.renderer.prepared.count == 3,
            "fixed fixture did not draw both geometries with Back culling");
    overlap := webgpu_read_texture(instance, device, queue, target.texture, target.width, target.height);
    defer array_free(overlap);
    if !sgcheck(overlap.count == target.width * target.height * 4, "fixture readback failed") return false;
    center := ((target.height / 2) * target.width + target.width / 2) * 4;
    check_shader_pixel(overlap.data + center, .{ 0, 0, 1 }, 5.4, 8);

    far_mesh.manual_render = true;
    sgcheck(update(graph, target) == .DRAWN, "near-only frame failed");
    near_only := webgpu_read_texture(instance, device, queue, target.texture, target.width, target.height);
    defer array_free(near_only);
    if !sgcheck(near_only.count == overlap.count, "near-only readback failed") return false;
    for channel: 0..3 {
        sgcheck(near_only[center + channel] == overlap[center + channel], "far draw defeated near depth");
    }

    ogpu.set_rotation(*near_mesh.transform, 0, 0.6, 0);
    sgcheck(update(graph, target) == .DRAWN, "normal rotation frame failed");
    rotated := webgpu_read_texture(instance, device, queue, target.texture, target.width, target.height);
    defer array_free(rotated);
    if !sgcheck(rotated.count == overlap.count, "normal readback failed") return false;
    check_shader_pixel(rotated.data + center, .{ sin(0.6), 0, cos(0.6) }, 6 - 0.6 / cos(0.6), 10);
    sgcheck(abs(cast(s32) rotated[center] - cast(s32) near_only[center]) > 5,
            "normal rotation did not change lighting");

    near_mesh.manual_render = true;
    far_mesh.manual_render = false;
    sgcheck(update(graph, target) == .DRAWN, "far-only frame failed");
    far_only := webgpu_read_texture(instance, device, queue, target.texture, target.width, target.height);
    defer array_free(far_only);
    if !sgcheck(far_only.count == overlap.count, "fog readback failed") return false;
    check_shader_pixel(far_only.data + center, .{ 0, 0, 1 }, 8.4, 8);
    sgcheck(far_only[center + 1] > near_only[center + 1] + 80, "distance fog did not approach white");

    near_mesh.manual_render = false;
    ogpu.set_scale(*root.transform, .{ 1.3, 0.8, 0.6 });
    ogpu.set_rotation(*root.transform, 0.2, 0.4, 0.1);
    ogpu.set_scale(*near_mesh.transform, .{ 3, 2, 1 });
    ogpu.set_rotation(*near_mesh.transform, 0.1, -0.3, 0.2);
    sgcheck(update(graph, target) == .DRAWN, "nested scaled normal frame failed");
    inverse := fixture_wm.inverse(near_mesh.world_matrix).values;
    slot := near_mesh.per_draw_slot.index;
    offset := slot * cast(s64) graph.renderer.per_draw.stride + ogpu.OBJECT_NORMAL_FLOAT * 4;
    normal := cast(*ogpu.Mat3) (graph.renderer.per_draw.mirror.data + offset);
    for axis: 0..2 {
        direction := ogpu.Vec3.{};
        direction.component[axis] = 1;
        actual := normalize(ogpu.mat3_mul_vector(normal.*, direction));
        // Inverse transpose column axis is inverse row axis (column-major storage).
        expected := normalize(ogpu.Vec3.{ inverse[axis], inverse[axis + 4], inverse[axis + 8] });
        sgcheck(length(actual - expected) < 0.00001, "uploaded nested normal axis % differs", axis);
    }
    sgcheck(normal.x.w == 0 && normal.y.w == 0 && normal.z.w == 0, "Mat3 column padding is not zero");
    return true;
}

// Independent scalar form of fs at the centre of an axis-facing box, with a few pixels' tolerance.
check_shader_pixel :: (pixel: *u8, normal: ogpu.Vec3, distance: float, tolerance: s32) {
    lighting := (-0.3 * normal.x + 0.8 * normal.y + 0.6 * normal.z) / sqrt(1.09);
    base := ogpu.Vec3.{ 1, 0.5, 0.2 } * (1 - 0.5 * lighting) + ogpu.Vec3.{ 0, -distance * 0.1, 0 };
    ramp := clamp((distance - 4) / 6, 0.0, 1.0);
    fog := ramp * ramp * (3 - 2 * ramp);
    expected := base * (1 - fog) + ogpu.Vec3.{ 1, 1, 1 } * fog;
    for channel: 0..2 {
        value := cast(s32) (clamp(expected.component[channel], 0.0, 1.0) * 255 + 0.5);
        sgcheck(abs(cast(s32) pixel[channel] - value) <= tolerance,
                "shader channel %: got %, expected % +/- %", channel, pixel[channel], value, tolerance);
    }
}

#scope_file
fixture_wm :: #import "WGPU_Matrix";
