// Headless stencil checks: the production scene and staged shaders, an offscreen readable colour
// target, the writer-before-test frame, mask persistence, the dynamic reference, resize and
// suspension, the shared-pass reference default, rejection paths and partial cleanup.
//
// Build with:
//   jaic -import_dir modules examples/stencil/smoke.jai -exe stencil_smoke
#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "Math";
#import "Extensions/WebGPU";
support :: #import "Example_Support";
#load "stencil.jai";

SMOKE_FORMAT :: WGPUTextureFormat.RGBA8Unorm;

SMOKE_WIDTH :: 240;
SMOKE_HEIGHT :: 160;

SMOKE_TALL_WIDTH :: 160;
SMOKE_TALL_HEIGHT :: 240;

SMOKE_CLEAR_PIXEL :: s32.[0, 0, 0, 255];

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
    print("stencil smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);
    if result != 0 exit(result);
}

smoke_main :: () -> s32 {
    args := get_command_line_arguments();
    defer free(args.data);

    if args.count != 1 {
        print("usage: stencil_smoke\n");
        return 2;
    }

    return ifx run_smoke() then cast(s32) 0 else 1;
}

run_smoke :: () -> bool {
    checks, failures: s64;

    instance := wgpuCreateInstance(null);

    if !instance {
        log_error("stencil smoke: could not create a WebGPU instance");
        return false;
    }

    defer wgpuInstanceRelease(instance);

    adapter := webgpu_request_adapter(instance);

    if !adapter {
        log_error("stencil smoke: no GPU adapter");
        return false;
    }

    defer wgpuAdapterRelease(adapter);

    device := support.request_device(instance, adapter);

    if !device {
        log_error("stencil smoke: could not create a device");
        return false;
    }

    defer wgpuDeviceRelease(device);

    root, root_ok := tgpu.initFromDevice(device);

    if !root_ok return false;

    defer tgpu.destroy(*root);

    smoke_partial_cleanup(instance, device, *root, *checks, *failures);

    wgpuDevicePushErrorScope(device, .Validation);
    scene, scene_ok := stencil_create(*root, SMOKE_FORMAT);
    error_type, message := webgpu_pop_error_scope(instance, device);

    check(*checks, *failures, scene_ok && error_type == .NoError,
          "scene creation failed: % %", error_type, message);

    if !scene_ok return false;

    defer stencil_release(*scene);

    smoke_rotation_math(*checks, *failures);

    if !stencil_resize(*root, *scene, SMOKE_WIDTH, SMOKE_HEIGHT) {
        check(*checks, *failures, false, "could not resize the initial mask");
        return false;
    }

    color, color_ok := smoke_create_target(*root, SMOKE_WIDTH, SMOKE_HEIGHT);

    if !color_ok {
        check(*checks, *failures, false, "could not create the readable colour target");
        return false;
    }

    defer tgpu.release(*color);

    // A standalone stencil-only pass is offscreen and submits without a canvas.
    reader_state := tgpu.withCenteredViewport(scene.writer_state, cast(float32) SMOKE_WIDTH,
                                              cast(float32) SMOKE_HEIGHT,
                                              cast(float32) SMOKE_HEIGHT, cast(float32) SMOKE_HEIGHT);
    reader_target := tgpu.withStencilOnlyTarget(reader_state, .{ texture = scene.stencil });

    solo: [1] tgpu.Frame_Draw = .[tgpu.frameDraw(reader_target, 3)];
    check(*checks, *failures, tgpu.drawMany(solo) == .Drawn,
          "a standalone stencil-only draw was not drawn");

    wgpuDevicePushErrorScope(device, .Validation);

    pixels := smoke_draw_frame(instance, device, *root, *scene, color, 0.0);
    error_type, message = webgpu_pop_error_scope(instance, device);

    check(*checks, *failures, error_type == .NoError, "the identity frame had a validation error: % %",
          error_type, message);

    if !smoke_check_identity(pixels, *checks, *failures) return false;

    array_free(pixels);

    // 90 degrees per second: one second is a quarter turn.
    pixels = smoke_draw_frame(instance, device, *root, *scene, color, PI * 0.5);

    if !smoke_check_quarter_turn(pixels, *checks, *failures) return false;

    array_free(pixels);

    smoke_mask_persistence(instance, device, *root, *scene, *color, *checks, *failures);
    smoke_shared_pass(instance, device, *root, *scene, *color, *checks, *failures);
    smoke_resize(instance, device, *root, *scene, *color, *checks, *failures);
    smoke_rejections(*root, *scene, *color, *checks, *failures);

    print("stencil smoke: % checks, % failures\n", checks, failures);

    return failures == 0;
}

// --- Frame helpers ------------------------------------------------------------------------------

smoke_create_target :: (root: *tgpu.Root, width, height: s32) -> target: tgpu.Texture, success: bool {
    return tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = SMOKE_FORMAT,
        usage = .RenderAttachment | .CopySrc,
        label = "stencil smoke colour",
    });
}

smoke_draw_frame :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                     scene: *Stencil_Scene, color: tgpu.Texture, angle: float) -> [] u8 {
    if !stencil_write_angle(root, scene, angle) {
        log_error("stencil smoke: could not write the rotation for % radians", angle);
        return .[];
    }

    attachment: tgpu.Color_Attachment;
    attachment.view = color.native_view;
    attachment.clear_value = STENCIL_CLEAR;

    outcome := stencil_render(scene, attachment, color.width, color.height);

    if outcome != .Drawn {
        log_error("stencil smoke: frame at % radians returned %", angle, outcome);
        return .[];
    }

    return webgpu_read_texture(instance, device, root.queue, color.native_texture, color.width, color.height);
}

// --- Geometry -----------------------------------------------------------------------------------

stencil_triangle_vertices :: () -> [3][2] float {
    return .[
        .[0.0, 0.5],
        .[-0.5, -0.5],
        .[0.5, -0.5],
    ];
}

smoke_rotate :: (point: [2] float, angle: float) -> [2] float {
    cosine := cos(angle);
    sine := sin(angle);
    return .[cosine * point[0] + sine * point[1], -sine * point[0] + cosine * point[1]];
}

smoke_rotated_vertices :: (angle: float) -> [3][2] float {
    base := stencil_triangle_vertices();
    result: [3][2] float;

    for index: 0..2 result[index] = smoke_rotate(base[index], angle);

    return result;
}

smoke_edge :: (a, b, p: [2] float) -> float {
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
}

smoke_inside_triangle :: (p: [2] float, vertices: [3][2] float) -> bool {
    first := smoke_edge(vertices[0], vertices[1], p);
    second := smoke_edge(vertices[1], vertices[2], p);
    third := smoke_edge(vertices[2], vertices[0], p);

    return (first >= 0 && second >= 0 && third >= 0) ||
           (first <= 0 && second <= 0 && third <= 0);
}

// The UVs stay attached to their vertices while the positions rotate.
smoke_barycentric_uv :: (p: [2] float, vertices: [3][2] float) -> [2] float {
    uvs: [3][2] float = .[
        .[0.5, 1.0],
        .[0.0, 0.0],
        .[1.0, 0.0],
    ];

    denom := (vertices[1][1] - vertices[2][1]) * (vertices[0][0] - vertices[2][0]) +
             (vertices[2][0] - vertices[1][0]) * (vertices[0][1] - vertices[2][1]);
    wa := ((vertices[1][1] - vertices[2][1]) * (p[0] - vertices[2][0]) +
           (vertices[2][0] - vertices[1][0]) * (p[1] - vertices[2][1])) / denom;
    wb := ((vertices[2][1] - vertices[0][1]) * (p[0] - vertices[2][0]) +
           (vertices[0][0] - vertices[2][0]) * (p[1] - vertices[2][1])) / denom;
    wc := 1.0 - wa - wb;

    return .[
        wa * uvs[0][0] + wb * uvs[1][0] + wc * uvs[2][0],
        wa * uvs[0][1] + wb * uvs[1][1] + wc * uvs[2][1],
    ];
}

// The square viewport maps NDC to pixels inside the centered `min(width, height)` square.
smoke_pixel_for_ndc :: (ndc_x, ndc_y: float, width, height: s32) -> x: s32, y: s32 {
    side := cast(float) min(width, height);
    origin_x := (cast(float) width - side) * 0.5;
    origin_y := (cast(float) height - side) * 0.5;

    x = clamp(cast(s32) floor(origin_x + (ndc_x * 0.5 + 0.5) * side), 0, width - 1);
    y = clamp(cast(s32) floor(origin_y + (0.5 - ndc_y * 0.5) * side), 0, height - 1);

    return x, y;
}

smoke_ndc_at_pixel :: (x, y: s32, width, height: s32) -> [2] float {
    side := cast(float) min(width, height);
    origin_x := (cast(float) width - side) * 0.5;
    origin_y := (cast(float) height - side) * 0.5;

    return .[
        ((cast(float) x + 0.5 - origin_x) / side) * 2.0 - 1.0,
        1.0 - ((cast(float) y + 0.5 - origin_y) / side) * 2.0,
    ];
}

smoke_probe_ndc :: (width, height: s32, ndc: [2] float) -> [2] float {
    x, y := smoke_pixel_for_ndc(ndc[0], ndc[1], width, height);
    return smoke_ndc_at_pixel(x, y, width, height);
}

smoke_contains :: (width, height: s32, ndc: [2] float, angle: float) -> bool {
    return smoke_inside_triangle(smoke_probe_ndc(width, height, ndc), smoke_rotated_vertices(angle));
}

// --- Checks -------------------------------------------------------------------------------------

smoke_uv_pixel :: (uv: [2] float) -> [4] s32 {
    return .[
        cast(s32) floor(uv[0] * 255.0 + 0.5),
        cast(s32) floor(uv[1] * 255.0 + 0.5),
        0,
        255,
    ];
}

smoke_check_probe :: (pixels: [] u8, width, height: s32, ndc: [2] float,
                      expected: [4] s32, label: string, checks, failures: *s64) {
    x, y := smoke_pixel_for_ndc(ndc[0], ndc[1], width, height);
    pixel := pixel_at(pixels, width, x, y);

    check(checks, failures, near(pixel[0], expected[0], 4) && near(pixel[1], expected[1], 4) &&
                            near(pixel[2], expected[2], 4) && near(pixel[3], expected[3], 4),
          "% at (%, %): (%, %, %, %), expected (%, %, %, %)", label, x, y,
          pixel[0], pixel[1], pixel[2], pixel[3],
          expected[0], expected[1], expected[2], expected[3]);
}

pixel_at :: (pixels: [] u8, width, x, y: s32) -> [4] s32 {
    base := (y * width + x) * 4;

    return .[cast(s32) pixels[base], cast(s32) pixels[base + 1],
             cast(s32) pixels[base + 2], cast(s32) pixels[base + 3]];
}

near :: (value, expected, tolerance: s32) -> bool {
    return abs(value - expected) <= tolerance;
}

smoke_rotation_math :: (checks, failures: *s64) {
    columns := stencil_rotation_columns(PI * 0.5);
    moved := smoke_rotate(.[0.0, 0.5], PI * 0.5);

    check(checks, failures, abs(columns[0]) <= 0.001 && abs(columns[1] + 1.0) <= 0.001 &&
                            abs(columns[2] - 1.0) <= 0.001 && abs(columns[3]) <= 0.001,
          "the quarter-turn columns are (%, %, %, %)", columns[0], columns[1], columns[2], columns[3]);

    check(checks, failures, abs(moved[0] - 0.5) <= 0.001 && abs(moved[1]) <= 0.001,
          "the original top vertex moved to (%, %), expected right in clip space", moved[0], moved[1]);
}

smoke_check_identity :: (pixels: [] u8, checks, failures: *s64) -> bool {
    if pixels.count != SMOKE_WIDTH * SMOKE_HEIGHT * 4 {
        check(checks, failures, false, "the identity frame has % bytes", pixels.count);
        return false;
    }

    // The fixed triangle's centroid is inside and away from every edge.
    centroid := smoke_probe_ndc(SMOKE_WIDTH, SMOKE_HEIGHT, .[0.0, -1.0 / 6.0]);
    expected := smoke_uv_pixel(smoke_barycentric_uv(centroid, stencil_triangle_vertices()));

    smoke_check_probe(pixels, SMOKE_WIDTH, SMOKE_HEIGHT, .[0.0, -1.0 / 6.0], expected,
                      "identity interior", checks, failures);

    smoke_check_probe(pixels, SMOKE_WIDTH, SMOKE_HEIGHT, .[0.7, 0.7], SMOKE_CLEAR_PIXEL,
                      "identity exterior", checks, failures);

    bar := pixel_at(pixels, SMOKE_WIDTH, 4, SMOKE_HEIGHT / 2);
    check(checks, failures, bar[0] == 0 && bar[1] == 0 && bar[2] == 0 && bar[3] == 255,
          "identity bar is (%, %, %, %), expected clear", bar[0], bar[1], bar[2], bar[3]);

    return true;
}

smoke_check_quarter_turn :: (pixels: [] u8, checks, failures: *s64) -> bool {
    if pixels.count != SMOKE_WIDTH * SMOKE_HEIGHT * 4 {
        check(checks, failures, false, "the quarter-turn frame has % bytes", pixels.count);
        return false;
    }

    angle := PI * 0.5;

    // Inside the fixed mask and outside the rotated triangle, and the other way round.
    check(checks, failures, smoke_contains(SMOKE_WIDTH, SMOKE_HEIGHT, .[-0.2, -0.43], 0.0) &&
                            !smoke_contains(SMOKE_WIDTH, SMOKE_HEIGHT, .[-0.2, -0.43], angle),
          "the fixed-only probe is not fixed-only");
    check(checks, failures, !smoke_contains(SMOKE_WIDTH, SMOKE_HEIGHT, .[0.35, 0.0], 0.0) &&
                            smoke_contains(SMOKE_WIDTH, SMOKE_HEIGHT, .[0.35, 0.0], angle),
          "the rotated-only probe is not rotated-only");
    check(checks, failures, smoke_contains(SMOKE_WIDTH, SMOKE_HEIGHT, .[0.1, -0.1], 0.0) &&
                            smoke_contains(SMOKE_WIDTH, SMOKE_HEIGHT, .[0.1, -0.1], angle),
          "the overlap probe is not inside both triangles");

    smoke_check_probe(pixels, SMOKE_WIDTH, SMOKE_HEIGHT, .[-0.2, -0.43], SMOKE_CLEAR_PIXEL,
                      "quarter turn fixed-only", checks, failures);
    smoke_check_probe(pixels, SMOKE_WIDTH, SMOKE_HEIGHT, .[0.35, 0.0], SMOKE_CLEAR_PIXEL,
                      "quarter turn rotated-only", checks, failures);

    overlap := smoke_probe_ndc(SMOKE_WIDTH, SMOKE_HEIGHT, .[0.1, -0.1]);
    expected := smoke_uv_pixel(smoke_barycentric_uv(overlap, smoke_rotated_vertices(angle)));
    smoke_check_probe(pixels, SMOKE_WIDTH, SMOKE_HEIGHT, .[0.1, -0.1], expected,
                      "quarter turn overlap", checks, failures);

    return true;
}

// --- Mask persistence and the reference ---------------------------------------------------------

smoke_mask_persistence :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                           scene: *Stencil_Scene, color: tgpu.Texture, checks, failures: *s64) {
    record := scene.stencil.record;
    view_record := scene.stencil.view_record;

    angles: [4] float = .[PI * 0.5, PI, PI * 1.5, PI * 2.0];

    for angle: angles {
        pixels := smoke_draw_frame(instance, device, root, scene, color, angle);

        if pixels.count == 0 {
            check(checks, failures, false, "the persistence frame at % radians failed", angle);
            continue;
        }

        array_free(pixels);
    }

    check(checks, failures, !scene.mask_pending, "the mask stayed pending after successful frames");
    check(checks, failures, scene.stencil.record == record && scene.stencil.view_record == view_record,
          "the mask texture was replaced across frames");

    // A full revolution is identity again, and the same mask still clips it.
    pixels := smoke_draw_frame(instance, device, root, scene, color, PI * 2.0);

    if pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4 {
        centroid := smoke_probe_ndc(SMOKE_WIDTH, SMOKE_HEIGHT, .[0.0, -1.0 / 6.0]);
        expected := smoke_uv_pixel(smoke_barycentric_uv(centroid, stencil_triangle_vertices()));
        smoke_check_probe(pixels, SMOKE_WIDTH, SMOKE_HEIGHT, .[0.0, -1.0 / 6.0], expected,
                          "full revolution interior", checks, failures);
    } else {
        check(checks, failures, false, "the full revolution frame has % bytes", pixels.count);
    }

    array_free(pixels);

    // A mismatched positive reference draws nothing; the mask is untouched.
    state := tgpu.withStencilReference(scene.color_state, 2);
    pixels = smoke_draw_with_state(instance, device, root, scene, color, state, 1.0);

    if pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4 {
        center_x, center_y := smoke_pixel_for_ndc(0.0, -1.0 / 6.0, SMOKE_WIDTH, SMOKE_HEIGHT);
        center_pixel := pixel_at(pixels, SMOKE_WIDTH, center_x, center_y);
        check(checks, failures, center_pixel[0] == 0 && center_pixel[1] == 0 &&
                                center_pixel[2] == 0 && center_pixel[3] == 255,
              "reference 2 shaded (%, %, %, %), expected clear", center_pixel[0], center_pixel[1],
              center_pixel[2], center_pixel[3]);
    } else {
        check(checks, failures, false, "the reference 2 frame has % bytes", pixels.count);
    }

    array_free(pixels);

    // Reference 1 still clips after the mismatch.
    pixels = smoke_draw_frame(instance, device, root, scene, color, 0.0);

    if pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4 {
        centroid := smoke_probe_ndc(SMOKE_WIDTH, SMOKE_HEIGHT, .[0.0, -1.0 / 6.0]);
        expected := smoke_uv_pixel(smoke_barycentric_uv(centroid, stencil_triangle_vertices()));
        smoke_check_probe(pixels, SMOKE_WIDTH, SMOKE_HEIGHT, .[0.0, -1.0 / 6.0], expected,
                          "restored reference 1", checks, failures);
    }

    array_free(pixels);
}

// Draws the stencil-tested pipeline with a supplied state, for the mismatched reference.
smoke_draw_with_state :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                          scene: *Stencil_Scene, color: tgpu.Texture, state: tgpu.Draw_State,
                          angle: float) -> [] u8 {
    if !stencil_write_angle(root, scene, angle) return .[];

    side := cast(float32) min(color.width, color.height);
    sized := tgpu.withCenteredViewport(state, cast(float32) color.width, cast(float32) color.height, side, side);

    attachment: tgpu.Color_Attachment;
    attachment.view = color.native_view;
    attachment.clear_value = STENCIL_CLEAR;

    target := tgpu.withColorAttachment(sized, attachment);
    target = tgpu.withStencilAttachment(target, .{ texture = scene.stencil, load_op = .Load });

    if !target.state.pipeline.pipeline {
        log_error("stencil smoke: could not prepare the reference target");
        return .[];
    }

    draws: [1] tgpu.Frame_Draw = .[tgpu.frameDraw(target, 3)];

    if tgpu.drawMany(draws) != .Drawn {
        log_error("stencil smoke: the reference draw failed");
        return .[];
    }

    return webgpu_read_texture(instance, device, root.queue, color.native_texture, color.width, color.height);
}

// --- Shared pass with a default reference -------------------------------------------------------

// Draws twice in one native pass: an explicit reference 1 and a default state. The default state
// must set reference zero, so the second draw is clipped away instead of inheriting 1.
smoke_shared_pass :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                      scene: *Stencil_Scene, color: tgpu.Texture, checks, failures: *s64) {
    other_rotation, rotation_ok := tgpu.createUniform(root, [4] float32, stencil_rotation_columns(PI * 0.5));

    if !rotation_ok {
        check(checks, failures, false, "the shared pass could not create its rotation uniform");
        return;
    }

    defer tgpu.release(*other_rotation);

    other_group, group_ok := tgpu.createBindGroup(root, scene.layout,
        tgpu.Named_Entry.[tgpu.namedEntry("rotation", other_rotation)]);

    if !group_ok {
        check(checks, failures, false, "the shared pass could not create its group");
        return;
    }

    defer tgpu.release(*other_group);

    other_pipeline, pipeline_ok := tgpu.createRenderPipeline(root, .{
        vertex = tgpu.vertexFn(STENCIL_VERTEX_WGSL),
        fragment = tgpu.fragmentFn(STENCIL_FRAGMENT_WGSL),
        targets = .{ format = SMOKE_FORMAT },
        depth_stencil = .{
            format = STENCIL_FORMAT,
            stencil_front = .{ compare = .Equal },
        },
        shared_layout = *scene.layout,
    });

    if !pipeline_ok {
        check(checks, failures, false, "the shared pass could not create its pipeline");
        return;
    }

    defer tgpu.release(*other_pipeline);

    side := cast(float32) min(color.width, color.height);
    first_state := tgpu.withStencilReference(
        tgpu.withPipelineGroup(scene.color_pipeline, scene.rotation_group), 1);
    second_state := tgpu.withPipelineGroup(other_pipeline, other_group);
    first_state = tgpu.withCenteredViewport(first_state, cast(float32) color.width,
                                            cast(float32) color.height, side, side);
    second_state = tgpu.withCenteredViewport(second_state, cast(float32) color.width,
                                             cast(float32) color.height, side, side);

    if !first_state.pipeline.pipeline || !second_state.pipeline.pipeline {
        check(checks, failures, false, "the shared pass could not prepare its states");
        return;
    }

    if !stencil_write_angle(root, scene, 0.0) {
        check(checks, failures, false, "the shared pass could not write identity");
        return;
    }

    encoded := smoke_record_shared_pass(device, root, scene, color, first_state, second_state);

    if !encoded {
        check(checks, failures, false, "the shared pass could not be recorded");
        return;
    }

    pixels := webgpu_read_texture(instance, device, root.queue, color.native_texture,
                                  color.width, color.height);

    if pixels.count != SMOKE_WIDTH * SMOKE_HEIGHT * 4 {
        check(checks, failures, false, "the shared pass frame has % bytes", pixels.count);
        array_free(pixels);
        return;
    }

    angle := PI * 0.5;
    overlap := smoke_probe_ndc(SMOKE_WIDTH, SMOKE_HEIGHT, .[0.1, -0.1]);
    fixed_uv := smoke_barycentric_uv(overlap, stencil_triangle_vertices());
    rotated_uv := smoke_barycentric_uv(overlap, smoke_rotated_vertices(angle));

    // The probe must distinguish the first draw's identity triangle from the second's quarter turn.
    check(checks, failures, abs(cast(s32) floor(fixed_uv[1] * 255.0 + 0.5) -
                                            cast(s32) floor(rotated_uv[1] * 255.0 + 0.5)) > 16,
          "the shared-pass probe cannot tell the two gradients apart");

    smoke_check_probe(pixels, SMOKE_WIDTH, SMOKE_HEIGHT, .[0.1, -0.1], smoke_uv_pixel(fixed_uv),
                      "shared pass default reference", checks, failures);

    array_free(pixels);
}

smoke_record_shared_pass :: (device: WGPUDevice, root: *tgpu.Root, scene: *Stencil_Scene,
                             color: tgpu.Texture, first_state, second_state: tgpu.Draw_State) -> bool {
    if !scene.stencil.root return false;

    color_attachment: WGPURenderPassColorAttachment;
    color_attachment.view = color.native_view;
    color_attachment.loadOp = .Clear;
    color_attachment.storeOp = .Store;
    color_attachment.clearValue = STENCIL_CLEAR;

    stencil_attachment: WGPURenderPassDepthStencilAttachment;
    stencil_attachment.view = scene.stencil.native_view;
    stencil_attachment.stencilLoadOp = .Load;
    stencil_attachment.stencilStoreOp = .Store;

    desc: WGPURenderPassDescriptor;
    desc.colorAttachmentCount = 1;
    desc.colorAttachments = *color_attachment;
    desc.depthStencilAttachment = *stencil_attachment;

    encoder := wgpuDeviceCreateCommandEncoder(device, null);
    if !encoder return false;

    recorded := false;
    pass := wgpuCommandEncoderBeginRenderPass(encoder, *desc);

    if pass {
        first_ok := tgpu.drawToPass(pass, first_state, 3);
        second_ok := tgpu.drawToPass(pass, second_state, 3);
        recorded = first_ok && second_ok;
        wgpuRenderPassEncoderEnd(pass);
        wgpuRenderPassEncoderRelease(pass);
    }

    commands := wgpuCommandEncoderFinish(encoder, null);
    wgpuCommandEncoderRelease(encoder);

    if !commands {
        log_error("stencil smoke: could not finish the shared pass encoder");
        return false;
    }

    wgpuQueueSubmit(root.queue, 1, *commands);
    wgpuCommandBufferRelease(commands);

    return recorded;
}

// --- Resize and suspension ----------------------------------------------------------------------

smoke_resize :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                 scene: *Stencil_Scene, color: tgpu.Texture, checks, failures: *s64) {
    // Tall extent: the square viewport is centered with top and bottom bars.
    if !stencil_resize(root, scene, SMOKE_TALL_WIDTH, SMOKE_TALL_HEIGHT) {
        check(checks, failures, false, "the tall resize failed");
        return;
    }

    check(checks, failures, scene.mask_pending, "the tall resize did not mark the mask pending");

    tall, tall_ok := smoke_create_target(root, SMOKE_TALL_WIDTH, SMOKE_TALL_HEIGHT);

    if !tall_ok {
        check(checks, failures, false, "could not create the tall target");
        return;
    }

    #if tgpu.LEDGER_DEBUG {
        live_before := tgpu.rootLiveCount(root);
        if !stencil_resize(root, scene, SMOKE_TALL_WIDTH, SMOKE_TALL_HEIGHT) {
            check(checks, failures, false, "the ledger resize failed");
        }
        check(checks, failures, tgpu.rootLiveCount(root) == live_before,
              "the ledger count changed from % to % across a resize", live_before, tgpu.rootLiveCount(root));
    }

    // The first frame on the fresh texture writes at identity, then tests at the quarter turn.
    pixels := smoke_draw_frame(instance, device, root, scene, tall, PI * 0.5);

    if pixels.count == SMOKE_TALL_WIDTH * SMOKE_TALL_HEIGHT * 4 {
        smoke_check_probe(pixels, SMOKE_TALL_WIDTH, SMOKE_TALL_HEIGHT, .[0.1, -0.1],
                          smoke_uv_pixel(smoke_barycentric_uv(
                              smoke_probe_ndc(SMOKE_TALL_WIDTH, SMOKE_TALL_HEIGHT, .[0.1, -0.1]),
                              smoke_rotated_vertices(PI * 0.5))),
                          "tall first frame overlap", checks, failures);
    } else {
        check(checks, failures, false, "the tall quarter-turn frame has % bytes", pixels.count);
    }

    array_free(pixels);

    pixels = smoke_draw_frame(instance, device, root, scene, tall, 0.0);

    if pixels.count == SMOKE_TALL_WIDTH * SMOKE_TALL_HEIGHT * 4 {
        centroid := smoke_probe_ndc(SMOKE_TALL_WIDTH, SMOKE_TALL_HEIGHT, .[0.0, -1.0 / 6.0]);
        expected := smoke_uv_pixel(smoke_barycentric_uv(centroid, stencil_triangle_vertices()));
        smoke_check_probe(pixels, SMOKE_TALL_WIDTH, SMOKE_TALL_HEIGHT, .[0.0, -1.0 / 6.0], expected,
                          "tall identity interior", checks, failures);

        top_bar := pixel_at(pixels, SMOKE_TALL_WIDTH, SMOKE_TALL_WIDTH / 2, 4);
        check(checks, failures, top_bar[0] == 0 && top_bar[1] == 0 && top_bar[2] == 0 && top_bar[3] == 255,
              "the tall top bar is (%, %, %, %), expected clear", top_bar[0], top_bar[1], top_bar[2], top_bar[3]);
    }

    array_free(pixels);

    tgpu.release(*tall);

    // A zero extent allocates nothing and draws nothing.
    previous := scene.stencil.record;

    check(checks, failures, !stencil_resize(root, scene, 0, 0), "a zero extent was accepted by resize");
    check(checks, failures, scene.stencil.record == previous, "a zero extent replaced the mask");

    attachment: tgpu.Color_Attachment;
    attachment.view = color.native_view;
    check(checks, failures, stencil_render(scene, attachment, 0, 0) == .Skipped,
          "a zero extent was not skipped by the renderer");

    // Restored wide extent rebuilds the square mask and requires a fresh write.
    if !stencil_resize(root, scene, SMOKE_WIDTH, SMOKE_HEIGHT) {
        check(checks, failures, false, "the restored resize failed");
        return;
    }

    check(checks, failures, scene.mask_pending, "the restored mask is not pending");

    pixels = smoke_draw_frame(instance, device, root, scene, color, PI * 0.5);

    if pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4 {
        smoke_check_probe(pixels, SMOKE_WIDTH, SMOKE_HEIGHT, .[0.1, -0.1],
                          smoke_uv_pixel(smoke_barycentric_uv(
                              smoke_probe_ndc(SMOKE_WIDTH, SMOKE_HEIGHT, .[0.1, -0.1]),
                              smoke_rotated_vertices(PI * 0.5))),
                          "restored first frame overlap", checks, failures);

        smoke_check_probe(pixels, SMOKE_WIDTH, SMOKE_HEIGHT, .[-0.2, -0.43], SMOKE_CLEAR_PIXEL,
                          "restored fixed-only", checks, failures);
    }

    array_free(pixels);
}

// --- Rejections ---------------------------------------------------------------------------------

smoke_rejections :: (root: *tgpu.Root, scene: *Stencil_Scene, color: tgpu.Texture, checks, failures: *s64) {
    // A colour target after a stencil-only pass is the only valid order.
    side := cast(float32) min(color.width, color.height);
    writer_state := tgpu.withCenteredViewport(scene.writer_state, cast(float32) color.width,
                                              cast(float32) color.height, side, side);
    writer_target := tgpu.withStencilOnlyTarget(writer_state, .{ texture = scene.stencil });

    colour_state := tgpu.withCenteredViewport(scene.color_state, cast(float32) color.width,
                                              cast(float32) color.height, side, side);
    colour_attachment: tgpu.Color_Attachment;
    colour_attachment.view = color.native_view;
    colour_target := tgpu.withColorAttachment(colour_state, colour_attachment);
    colour_target = tgpu.withStencilAttachment(colour_target, .{ texture = scene.stencil, load_op = .Load });

    reversed: [2] tgpu.Frame_Draw = .[
        tgpu.frameDraw(colour_target, 3),
        tgpu.frameDraw(writer_target, 3),
    ];
    check(checks, failures, tgpu.drawMany(reversed) == .Failed,
          "a stencil-only pass after a colour pass was accepted");

    // Wrong pipeline kinds for each target constructor.
    bad_colour := tgpu.withColorAttachment(scene.writer_state, colour_attachment);
    check(checks, failures, bad_colour.state.pipeline.pipeline == null,
          "a stencil-only pipeline accepted a colour attachment");

    bad_stencil := tgpu.withStencilOnlyTarget(scene.color_state, .{ texture = scene.stencil });
    check(checks, failures, bad_stencil.state.pipeline.pipeline == null,
          "a colour pipeline accepted a stencil-only target");

    // A wrong-format texture and a foreign-root texture are rejected.
    bad: tgpu.Draw_Target;

    wrong, wrong_ok := tgpu.createTexture(root, .{
        width = 8, height = 8, format = SMOKE_FORMAT, usage = .RenderAttachment,
    });
    check(checks, failures, wrong_ok, "could not create the wrong-format texture");

    if wrong_ok {
        bad = tgpu.withStencilAttachment(colour_target, .{ texture = wrong });
        check(checks, failures, bad.state.pipeline.pipeline == null,
              "a colour texture was accepted as a stencil attachment");
        tgpu.release(*wrong);
    }

    other_root, other_ok := tgpu.initFromDevice(root.device);

    if other_ok {
        foreign, foreign_ok := tgpu.createTexture(*other_root, .{
            width = 8, height = 8, format = STENCIL_FORMAT, usage = .RenderAttachment,
        });

        if foreign_ok {
            bad = tgpu.withStencilAttachment(colour_target, .{ texture = foreign });
            check(checks, failures, bad.state.pipeline.pipeline == null,
                  "a stencil texture from another root was accepted");
        } else {
            check(checks, failures, false, "could not create the foreign stencil texture");
        }

        tgpu.destroy(*other_root);
    } else {
        check(checks, failures, false, "could not create a second root");
    }

    // A released stencil texture is rejected at construction and at submission.
    tgpu.release(*scene.stencil);

    bad = tgpu.withStencilAttachment(colour_target, .{ texture = scene.stencil });
    check(checks, failures, bad.state.pipeline.pipeline == null,
          "a released stencil texture was accepted");

    check(checks, failures, stencil_render(scene, colour_attachment, color.width, color.height) == .Failed,
          "a render without a stencil texture was not failed");
}

// --- Partial cleanup ----------------------------------------------------------------------------

// An undefined colour format is rejected after the uniforms, layout, groups and writer pipeline
// exist. The scene factory must release them; the leak report confirms.
smoke_partial_cleanup :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, checks, failures: *s64) {
    wgpuDevicePushErrorScope(device, .Validation);

    scene, ok := stencil_create(root, .Undefined);

    _, _ = webgpu_pop_error_scope(instance, device);

    check(checks, failures, !ok, "an undefined colour format created a scene");

    if ok stencil_release(*scene);
}

check :: (checks: *s64, failures: *s64, ok: bool, message: string, args: ..Any) {
    checks.* += 1;

    if ok return;

    failures.* += 1;
    print("FAIL: %\n", tprint(message, ..args));
}
