// Offscreen triangle checks. Build with:
//   jaic -import_dir modules examples/triangle/smoke.jai -exe triangle_smoke
#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "File";
#import "Math";
#import "Extensions/WebGPU";
#import "Extensions/Image";
#load "triangle.jai";

SMOKE_WIDTH :: 320;
SMOKE_HEIGHT :: 200;
SMOKE_FORMAT :: WGPUTextureFormat.RGBA8Unorm;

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
    print("triangle smoke memory: % allocations, % bytes leaked\n", count, bytes);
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
            print("usage: triangle_smoke [--png PATH]\n");
            return 2;
        }
    }

    if !run_smoke(png_path) return 1;
    return 0;
}

// --- Offscreen smoke check ----------------------------------------------------------------------

run_smoke :: (png_path: string) -> bool {
    checks, failures: s64;

    instance := wgpuCreateInstance(null);

    if !instance {
        log_error("triangle smoke: could not create a WebGPU instance");
        return false;
    }

    defer wgpuInstanceRelease(instance);

    adapter := webgpu_request_adapter(instance);

    if !adapter {
        log_error("triangle smoke: no GPU adapter");
        return false;
    }

    defer wgpuAdapterRelease(adapter);

    device := webgpu_request_device(instance, adapter);

    if !device {
        log_error("triangle smoke: could not create a device");
        return false;
    }

    defer wgpuDeviceRelease(device);

    root, root_ok := tgpu.initFromDevice(device);

    if !root_ok return false;

    defer tgpu.destroy(*root);

    triangle, triangle_ok := create_triangle_checked(instance, device, *root, SMOKE_FORMAT);

    if !triangle_ok return false;

    // CPU-side resolver and pipeline-shape checks, before any draw.
    smoke_resolution_checks(*triangle, *checks, *failures);

    // The capture path is new; the plain pipeline builder must still work.
    smoke_compat_pipeline(instance, device, *root, *triangle, *checks, *failures);

    // Scalar creation, initial upload and a second write under a validation scope.
    smoke_scalar_uniform(instance, device, *root, *checks, *failures);

    // Root-owned lifetimes: empty/repeated destroy, release order, copied handles, failed
    // factories and independent roots on the same device.
    #if tgpu.LEDGER_DEBUG {
        smoke_root_lifetimes(instance, adapter, device, *root, *triangle, *checks, *failures);
    }
    if !smoke_ledger_reuse(device, *checks, *failures) return false;

    // Acquisition statuses that the local window system cannot trigger reliably.
    smoke_acquisition_mapping(*checks, *failures);

    // A draw with only a view clears to transparent black. The corner must keep all four bytes.
    pixels := smoke_render(instance, device, *root, *triangle, SMOKE_WIDTH, SMOKE_HEIGHT);

    check(*checks, *failures, pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4, "the 320 x 200 frame has % bytes", pixels.count);

    if pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4 {
        center := pixel_at(pixels, SMOKE_WIDTH, SMOKE_WIDTH / 2, SMOKE_HEIGHT / 2);
        corner := pixel_at(pixels, SMOKE_WIDTH, 2, 2);

        // Barycentric weights at the centre are (0.5, 0.25, 0.25): red, then green and blue.
        check(*checks, *failures, near(center[0], 128, 4) && near(center[1], 64, 4) && near(center[2], 64, 4),
              "white tint centre is (%, %, %, %), expected RGB about (128, 64, 64)", center[0], center[1], center[2], center[3]);

        check(*checks, *failures, corner[0] == 0 && corner[1] == 0 && corner[2] == 0 && corner[3] == 0,
              "default corner is (%, %, %, %), expected transparent black", corner[0], corner[1], corner[2], corner[3]);

        check_bounds(pixels, SMOKE_WIDTH, SMOKE_HEIGHT, *checks, *failures, "320 x 200");
    }

    array_free(pixels);

    // The same pipeline and aspect buffer at 200 x 320: the correction keeps the triangle
    // about 120 x 120 pixels instead of stretching it with the target.
    pixels = smoke_render(instance, device, *root, *triangle, SMOKE_HEIGHT, SMOKE_WIDTH);

    check(*checks, *failures, pixels.count == SMOKE_HEIGHT * SMOKE_WIDTH * 4, "the 200 x 320 frame has % bytes", pixels.count);

    if pixels.count == SMOKE_HEIGHT * SMOKE_WIDTH * 4 {
        center := pixel_at(pixels, SMOKE_HEIGHT, SMOKE_HEIGHT / 2, SMOKE_WIDTH / 2);
        corner := pixel_at(pixels, SMOKE_HEIGHT, 2, 2);

        check(*checks, *failures, near(center[0], 128, 4) && near(center[1], 64, 4) && near(center[2], 64, 4),
              "portrait centre is (%, %, %, %), expected RGB about (128, 64, 64)", center[0], center[1], center[2], center[3]);

        check(*checks, *failures, corner[0] == 0 && corner[1] == 0 && corner[2] == 0 && corner[3] == 0,
              "portrait corner is (%, %, %, %), expected transparent black", corner[0], corner[1], corner[2], corner[3]);

        check_bounds(pixels, SMOKE_HEIGHT, SMOKE_WIDTH, *checks, *failures, "200 x 320");
    }

    array_free(pixels);

    // An explicit clear is copied verbatim, alpha included.
    magenta := WGPUColor.{ 1.0, 0.0, 1.0, 0.5 };
    pixels = smoke_render(instance, device, *root, *triangle, SMOKE_WIDTH, SMOKE_HEIGHT, *magenta);

    check(*checks, *failures, pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4, "the magenta frame has % bytes", pixels.count);

    if pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4 {
        center := pixel_at(pixels, SMOKE_WIDTH, SMOKE_WIDTH / 2, SMOKE_HEIGHT / 2);
        corner := pixel_at(pixels, SMOKE_WIDTH, 2, 2);

        check(*checks, *failures, near(corner[0], 255, 1) && corner[1] <= 1 && near(corner[2], 255, 1) && near(corner[3], 128, 1),
              "explicit clear corner is (%, %, %, %), expected about (255, 0, 255, 128)", corner[0], corner[1], corner[2], corner[3]);

        check(*checks, *failures, near(center[0], 128, 4) && near(center[1], 64, 4) && near(center[2], 64, 4),
              "magenta-clear centre is (%, %, %, %), expected the triangle's colour", center[0], center[1], center[2], center[3]);
    }

    array_free(pixels);

    // The next draw without an override returns to transparent black.
    pixels = smoke_render(instance, device, *root, *triangle, SMOKE_WIDTH, SMOKE_HEIGHT);

    if pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4 {
        corner := pixel_at(pixels, SMOKE_WIDTH, 2, 2);

        check(*checks, *failures, corner[0] == 0 && corner[1] == 0 && corner[2] == 0 && corner[3] == 0,
              "the default clear after an override is (%, %, %, %)", corner[0], corner[1], corner[2], corner[3]);
    } else {
        check(*checks, *failures, false, "the restored-default frame has % bytes", pixels.count);
    }

    array_free(pixels);

    // The explicit pass entry point records the same draw for callers managing their own pass.
    smoke_manual_pass(instance, device, *root, *triangle, *checks, *failures);

    // A capture backed by a different device must be rejected before pipeline creation. The
    // rejection is expected, so it prints one TypeGPU error line to the log.
    print("triangle smoke: the next error is the expected other-device rejection\n");
    smoke_other_device_capture(instance, adapter, *root, *triangle, *checks, *failures);

    // Update the captured tint and redraw: the green and blue vertex contributions must disappear
    // while the captured aspect still shapes the triangle.
    if !tgpu.write(*root, triangle.tint, float32.[1.0, 0.0, 0.0, 1.0]) return false;

    pixels = smoke_render(instance, device, *root, *triangle, SMOKE_WIDTH, SMOKE_HEIGHT);

    check(*checks, *failures, pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4, "the red frame has % bytes", pixels.count);

    if pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4 {
        center := pixel_at(pixels, SMOKE_WIDTH, SMOKE_WIDTH / 2, SMOKE_HEIGHT / 2);
        corner := pixel_at(pixels, SMOKE_WIDTH, 2, 2);

        check(*checks, *failures, near(center[0], 128, 4) && center[1] <= 3 && center[2] <= 3,
              "red tint centre is (%, %, %, %), expected about (128, 0, 0)", center[0], center[1], center[2], center[3]);

        check(*checks, *failures, corner[0] == 0 && corner[1] == 0 && corner[2] == 0 && corner[3] == 0,
              "red frame corner is (%, %, %, %)", corner[0], corner[1], corner[2], corner[3]);

        if png_path.count {
            image := Image.{ width = SMOKE_WIDTH, height = SMOKE_HEIGHT, format = .RGBA8, pixels = pixels };
            png := encode_png(image);

            defer array_free(png);

            check(*checks, *failures, write_entire_file(png_path, png.data, png.count), "could not write %", png_path);
        }
    }

    array_free(pixels);

    print("triangle smoke: % checks, % failed\n", checks, failures);

    return failures == 0;
}

// Resolves the pipeline's vertex and fragment captures and checks the generated declarations,
// visibility and binding numbers. The generated group is the only group, at index 0, and a uniform
// captured by both stages merges into one entry with both visibility flags.
smoke_resolution_checks :: (triangle: *Triangle, checks: *s64, failures: *s64) {
    aspect := tgpu.capture("aspect", triangle.aspect);

    bindings, ok := tgpu.resolveCaptures(.[aspect], .[]);

    defer array_free(bindings);

    check(checks, failures, ok && bindings.count == 1, "one vertex capture resolved to % entries", bindings.count);

    if ok && bindings.count == 1 {
        binding := bindings[0];

        check(checks, failures, binding.binding == 0, "the vertex capture has binding %", binding.binding);
        check(checks, failures, binding.visibility == .Vertex, "the vertex capture visibility is %", binding.visibility);
        check(checks, failures, binding.size == 4, "the vertex capture size is %", binding.size);

        declarations := tgpu.declarationsForStage(bindings, 0, .Vertex);

        defer free(declarations);

        check(checks, failures, declarations == "@group(0) @binding(0) var<uniform> aspect: f32;\n",
              "unexpected declaration '%'", declarations);

        moved := tgpu.declarationsForStage(bindings, 1, .Vertex);

        defer free(moved);

        check(checks, failures, moved == "@group(1) @binding(0) var<uniform> aspect: f32;\n",
              "unexpected moved declaration '%'", moved);
    }

    tint := tgpu.capture("tint", triangle.tint);
    captured, captured_ok := tgpu.resolveCaptures(.[aspect], .[tint]);

    defer array_free(captured);

    check(checks, failures, captured_ok && captured.count == 2, "the pipeline captures resolved to % entries", captured.count);

    if captured_ok && captured.count == 2 {
        check(checks, failures, captured[0].binding == 0 && captured[0].visibility == .Vertex,
              "the vertex binding is % with visibility %", captured[0].binding, captured[0].visibility);
        check(checks, failures, captured[1].binding == 1 && captured[1].visibility == .Fragment,
              "the fragment binding is % with visibility %", captured[1].binding, captured[1].visibility);
        check(checks, failures, captured[1].size == 16, "the tint size is %", captured[1].size);

        fragment_declarations := tgpu.declarationsForStage(captured, 0, .Fragment);

        defer free(fragment_declarations);

        check(checks, failures, fragment_declarations == "@group(0) @binding(1) var<uniform> tint: vec4f;\n",
              "unexpected fragment declaration '%'", fragment_declarations);
    }

    check(checks, failures, triangle.pipeline.group_index == 0,
          "the generated group is at index %, expected 0", triangle.pipeline.group_index);

    both, both_ok := tgpu.resolveCaptures(.[aspect], .[aspect]);

    defer array_free(both);

    check(checks, failures, both_ok && both.count == 1, "a shared capture resolved to % entries", both.count);

    if both_ok && both.count == 1 {
        check(checks, failures, both[0].visibility == (.Vertex | .Fragment),
              "a shared capture has visibility %", both[0].visibility);
    }

    conflicting := tint;
    conflicting.name = aspect.name;
    rejected, accepted := tgpu.resolveCaptures(.[aspect], .[conflicting]);
    check(checks, failures, !accepted && rejected.data == null && rejected.count == 0 && rejected.allocated == 0,
          "a failed capture merge did not return an empty array");
    if accepted array_free(rejected);
}

smoke_compat_pipeline :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, triangle: *Triangle, checks: *s64, failures: *s64) {
    wgpuDevicePushErrorScope(device, .Validation);

    pipeline, built := tgpu.createRenderPipeline(root, .{
        vertex_buffer = triangle.vertex_buffer,
        vertex = tgpu.vertexFn(COMPAT_VERTEX_WGSL),
        fragment = tgpu.fragmentFn(COMPAT_FRAGMENT_WGSL),
        targets = .{ format = SMOKE_FORMAT },
    });

    error_type, message := webgpu_pop_error_scope(instance, device);

    check(checks, failures, built && pipeline.pipeline != null && error_type == .NoError,
          "a pipeline without captures failed: % %", error_type, message);

}

smoke_scalar_uniform :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, checks: *s64, failures: *s64) {
    wgpuDevicePushErrorScope(device, .Validation);

    probe, ok := tgpu.createUniform(root, float32, 0.5);

    if ok ok = tgpu.write(root, probe, 0.75);

    error_type, message := webgpu_pop_error_scope(instance, device);

    check(checks, failures, ok && error_type == .NoError,
          "scalar uniform create/write failed: % %", error_type, message);

}

smoke_other_device_capture :: (instance: WGPUInstance, adapter: WGPUAdapter, root: *tgpu.Root, triangle: *Triangle, checks: *s64, failures: *s64) {
    other_device := webgpu_request_device(instance, adapter);

    if !other_device {
        check(checks, failures, false, "could not create a second device");
        return;
    }

    defer wgpuDeviceRelease(other_device);

    other_root, other_ok := tgpu.initFromDevice(other_device);

    if !other_ok {
        check(checks, failures, false, "could not make a root for the second device");
        return;
    }

    defer tgpu.destroy(*other_root);

    other_uniform, uniform_ok := tgpu.createUniform(*other_root, float32, 1.0);

    if !uniform_ok {
        check(checks, failures, false, "could not create a uniform on the second device");
        return;
    }

    _, bogus_ok := tgpu.createRenderPipeline(root, .{
        vertex_buffer = triangle.vertex_buffer,
        vertex = tgpu.vertexFn(VERTEX_WGSL,
                               uniforms = .[tgpu.capture("aspect", other_uniform)]),
        fragment = tgpu.fragmentFn(FRAGMENT_WGSL,
                                   uniforms = .[tgpu.capture("tint", triangle.tint)]),
        targets = .{ format = SMOKE_FORMAT },
    });

    check(checks, failures, !bogus_ok, "a capture from another device was accepted");

}

smoke_render :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, triangle: *Triangle, width, height: s32, clear: *WGPUColor = null) -> [] u8 {
    texture, texture_ok := create_offscreen_texture(device, width, height);

    if !texture_ok return .[];

    defer wgpuTextureRelease(texture);

    view := wgpuTextureCreateView(texture, null);

    if !view {
        log_error("triangle smoke: could not make a texture view");
        return .[];
    }

    defer wgpuTextureViewRelease(view);

    if !ensure_aspect(root, triangle, width, height) return .[];

    for 1..3 {
        attachment: tgpu.Color_Attachment;
        attachment.view = view;

        if clear attachment.clear_value = clear.*;

        outcome := tgpu.draw(tgpu.withColorAttachment(triangle.draw_state, attachment), 3);

        if outcome != .Drawn {
            log_error("triangle smoke: standalone draw returned %", outcome);
            return .[];
        }
    }

    return webgpu_read_texture(instance, device, root.queue, texture, width, height);
}

create_offscreen_texture :: (device: WGPUDevice, width, height: s32) -> texture: WGPUTexture, success: bool {
    desc: WGPUTextureDescriptor;
    desc.label = to_string_view("triangle offscreen");
    desc.usage = .RenderAttachment | .CopySrc;
    desc.dimension = ._2D;
    desc.size = .{ width = cast(u32) width, height = cast(u32) height, depthOrArrayLayers = 1 };
    desc.format = SMOKE_FORMAT;
    desc.mipLevelCount = 1;
    desc.sampleCount = 1;

    texture = wgpuDeviceCreateTexture(device, *desc);

    if !texture {
        log_error("triangle smoke: could not create the offscreen texture");
        return null, false;
    }

    return texture, true;
}

// The bounding box of pixels that differ from the clear colour. The aspect correction should keep
// it about 120 x 120 in both 320 x 200 and 200 x 320 targets.
check_bounds :: (pixels: [] u8, width, height: s32, checks: *s64, failures: *s64, label: string) {
    min_x: s64 = width;
    min_y: s64 = height;
    max_x: s64 = -1;
    max_y: s64 = -1;
    count: s64;

    for y: 0..cast(s64) height - 1 {
        for x: 0..cast(s64) width - 1 {
            base := (y * width + x) * 4;
            red := cast(s32) pixels[base];
            green := cast(s32) pixels[base + 1];
            blue := cast(s32) pixels[base + 2];

            if abs(red) <= 6 && abs(green) <= 6 && abs(blue) <= 6 continue;

            count += 1;
            if x < min_x min_x = x;
            if x > max_x max_x = x;
            if y < min_y min_y = y;
            if y > max_y max_y = y;
        }
    }

    if count == 0 {
        check(checks, failures, false, "%: no non-background pixels", label);
        return;
    }

    bounds_width := max_x - min_x + 1;
    bounds_height := max_y - min_y + 1;

    check(checks, failures, near(cast(s32) bounds_width, 120, 3) && near(cast(s32) bounds_height, 120, 3),
          "%: the triangle bounds are % x %, expected about 120 x 120", label, bounds_width, bounds_height);

    print("%: % non-background pixels, bounds % x % (at %, %)\n", label, count, bounds_width, bounds_height, min_x, min_y);
}

pixel_at :: (pixels: [] u8, width: s64, x: s64, y: s64) -> [4] s32 {
    base := (y * width + x) * 4;

    return .[cast(s32) pixels[base], cast(s32) pixels[base + 1], cast(s32) pixels[base + 2], cast(s32) pixels[base + 3]];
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

// Maps acquisition statuses without needing a window that can produce every one.
smoke_acquisition_mapping :: (checks: *s64, failures: *s64) {
    action, suboptimal := tgpu.acquisitionAction(.SuccessOptimal, true);

    check(checks, failures, action == .DRAW && !suboptimal, "optimal acquisition mapped to % (suboptimal %)", action, suboptimal);

    action, suboptimal = tgpu.acquisitionAction(.SuccessSuboptimal, true);
    check(checks, failures, action == .DRAW && suboptimal, "suboptimal acquisition mapped to % (suboptimal %)", action, suboptimal);

    action, suboptimal = tgpu.acquisitionAction(WEBGPU_SURFACE_OCCLUDED, true);
    check(checks, failures, action == .SKIP, "occluded acquisition mapped to %", action);

    action, suboptimal = tgpu.acquisitionAction(.Timeout, false);
    check(checks, failures, action == .SKIP, "timeout acquisition mapped to %", action);

    action, suboptimal = tgpu.acquisitionAction(.Outdated, false);
    check(checks, failures, action == .RECONFIGURE, "outdated acquisition mapped to %", action);

    action, suboptimal = tgpu.acquisitionAction(.Lost, false);
    check(checks, failures, action == .RECONFIGURE, "lost acquisition mapped to %", action);

    action, suboptimal = tgpu.acquisitionAction(.Error, false);
    check(checks, failures, action == .FAIL, "error acquisition mapped to %", action);

    action, suboptimal = tgpu.acquisitionAction(.SuccessOptimal, false);
    check(checks, failures, action == .FAIL, "a success status without a texture mapped to %", action);
}

// Exercises the explicit pass entry point instead of the standalone draw.
smoke_manual_pass :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, triangle: *Triangle, checks: *s64, failures: *s64) {
    texture, texture_ok := create_offscreen_texture(device, SMOKE_WIDTH, SMOKE_HEIGHT);

    if !texture_ok {
        check(checks, failures, false, "manual pass: could not create a texture");
        return;
    }

    defer wgpuTextureRelease(texture);

    view := wgpuTextureCreateView(texture, null);

    if !view {
        check(checks, failures, false, "manual pass: could not create a view");
        return;
    }

    defer wgpuTextureViewRelease(view);

    if !ensure_aspect(root, triangle, SMOKE_WIDTH, SMOKE_HEIGHT) {
        check(checks, failures, false, "manual pass: could not write the aspect");
        return;
    }

    wgpuDevicePushErrorScope(device, .Validation);

    color: WGPURenderPassColorAttachment;
    color.view = view;
    color.loadOp = .Clear;
    color.storeOp = .Store;

    pass_desc: WGPURenderPassDescriptor;
    pass_desc.colorAttachmentCount = 1;
    pass_desc.colorAttachments = *color;

    encoded := false;
    encoder := wgpuDeviceCreateCommandEncoder(device, null);

    if encoder {
        pass := wgpuCommandEncoderBeginRenderPass(encoder, *pass_desc);

        if pass {
            encoded = tgpu.drawToPass(pass, triangle.draw_state, 3);
            wgpuRenderPassEncoderEnd(pass);
            wgpuRenderPassEncoderRelease(pass);
        }

        commands := wgpuCommandEncoderFinish(encoder, null);
        wgpuCommandEncoderRelease(encoder);

        if commands {
            if encoded wgpuQueueSubmit(root.queue, 1, *commands);
            wgpuCommandBufferRelease(commands);
        } else {
            encoded = false;
        }
    }

    error_type, message := webgpu_pop_error_scope(instance, device);

    check(checks, failures, encoded && error_type == .NoError, "manual drawToPass failed: % %", error_type, message);

    pixels := webgpu_read_texture(instance, device, root.queue, texture, SMOKE_WIDTH, SMOKE_HEIGHT);

    defer array_free(pixels);

    check(checks, failures, pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4, "manual frame has % bytes", pixels.count);

    if pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4 {
        corner := pixel_at(pixels, SMOKE_WIDTH, 2, 2);
        center := pixel_at(pixels, SMOKE_WIDTH, SMOKE_WIDTH / 2, SMOKE_HEIGHT / 2);

        check(checks, failures, corner[0] == 0 && corner[1] == 0 && corner[2] == 0 && corner[3] == 0,
              "manual corner is (%, %, %, %), expected transparent black", corner[0], corner[1], corner[2], corner[3]);

        check(checks, failures, center[0] + center[1] + center[2] > 30,
              "manual centre is (%, %, %, %)", center[0], center[1], center[2], center[3]);
    }
}

// Checks the root-owned ledger independently of the main triangle. Extra roots share the device;
// each has its own records and is destroyed before the device reference is released.
smoke_ledger_reuse :: (device: WGPUDevice, checks: *s64, failures: *s64) -> bool {
    root, ok := tgpu.initFromDevice(device);
    if !ok return false;
    defer tgpu.destroy(*root);

    other, other_ok := tgpu.initFromDevice(device);
    if !other_ok return false;
    defer tgpu.destroy(*other);
    pinned, pinned_ok := tgpu.createUniform(*other, float32, 1.0);
    if !pinned_ok return false;

    options := tgpu.Texture_Options.{ width = 8, height = 8, format = SMOKE_FORMAT };
    stale: tgpu.Texture;
    for cycle: 0..1023 {
        texture, texture_ok := tgpu.createTexture(*root, options);
        if !texture_ok return false;
        uniform, uniform_ok := tgpu.createUniform(*root, float32, 1.0);
        if !uniform_ok return false;

        if cycle == 0 stale = texture;
        if cycle == 1 {
            _, view_ok := tgpu.createTextureView(*root, stale);
            check(checks, failures, !view_ok, "a stale texture resolved after slot reuse");
            tgpu.release(*stale);
            view, current_ok := tgpu.createTextureView(*root, texture);
            check(checks, failures, current_ok,
                  "a stale texture release consumed the current texture");
            tgpu.release(*view);
        }

        if cycle == 0 {
            tgpu.release(*uniform);
            tgpu.release(*texture);
        } else {
            tgpu.release(*texture);
            tgpu.release(*uniform);
        }
    }
    check(checks, failures, root.records.count <= 4 && root.records.allocated <= 8,
          "ledger retained % slots after churn (capacity %)", root.records.count, root.records.allocated);
    check(checks, failures, tgpu.write(*other, pinned, 0.5), "ledger churn affected another root");
    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(*root) == 0, "ledger churn left live resources");
    }
    return true;
}

#if tgpu.LEDGER_DEBUG {
smoke_root_lifetimes :: (instance: WGPUInstance, adapter: WGPUAdapter, device: WGPUDevice, root: *tgpu.Root, triangle: *Triangle, checks: *s64, failures: *s64) {
    empty_root, empty_ok := tgpu.initFromDevice(device);

    check(checks, failures, empty_ok, "a second root could not start");

    if empty_ok {
        tgpu.destroy(*empty_root);
        tgpu.destroy(*empty_root);
        check(checks, failures, tgpu.rootLiveCount(*empty_root) == 0, "an empty root has live records");
    }

    trace_root, trace_ok := tgpu.initFromDevice(device);

    check(checks, failures, trace_ok, "a trace root could not start");

    if trace_ok {
        spare, spare_ok := tgpu.createUniform(*trace_root, float32, 1.0);
        check(checks, failures, spare_ok, "a trace-root spare uniform failed");
        defer array_free(trace_root.trace);

        subject, subject_ok := tgpu.createUniform(*trace_root, float32, 1.0);
        check(checks, failures, subject_ok, "a trace-root uniform failed");

        if subject_ok {
            tgpu.release(*spare);
            tgpu.rootEnableTrace(*trace_root);
            layout := tgpu.bindGroupLayout(0, .Fragment, cast(u64) 4);
            _, group_ok := tgpu.createBindGroup(*trace_root,
                .[layout],
                .[tgpu.uniformEntry(0, subject.buffer, 0, cast(u64) 4)]);

            check(checks, failures, group_ok, "a trace-root bind group failed");
            check(checks, failures, tgpu.rootLiveCount(*trace_root) == 3,
                  "the trace root has % live records, expected 3", tgpu.rootLiveCount(*trace_root));

            tgpu.destroy(*trace_root);

            trace := tgpu.rootTrace(*trace_root);

            check(checks, failures, trace.count == 3, "the disposal trace has % entries, expected 3", trace.count);

            if trace.count == 3 {
                check(checks, failures,
                      trace[0] == tgpu.Resource_Kind.BIND_GROUP &&
                      trace[1] == tgpu.Resource_Kind.BIND_GROUP_LAYOUT &&
                      trace[2] == tgpu.Resource_Kind.BUFFER,
                      "the disposal order is %, %, %", trace[0], trace[1], trace[2]);
            }
        } else {
            tgpu.destroy(*trace_root);
        }
    }

    copy_root, copy_ok := tgpu.initFromDevice(device);

    check(checks, failures, copy_ok, "a copy-test root could not start");

    if copy_ok {
        defer tgpu.destroy(*copy_root);

        subject, subject_ok := tgpu.createUniform(*copy_root, float32, 1.0);

        if subject_ok {
            copied := subject;
            tgpu.release(*copied);

            check(checks, failures, tgpu.rootLiveCount(*copy_root) == 0,
                  "the copied release left % live records", tgpu.rootLiveCount(*copy_root));

            print("triangle smoke: the next error is the expected write to a released copy\n");
            check(checks, failures, !tgpu.write(*copy_root, subject, 0.5),
                  "a copied handle did not observe the release");
        } else {
            check(checks, failures, false, "a copy-test uniform failed");
        }
    }

    fail_root, fail_ok := tgpu.initFromDevice(device);

    check(checks, failures, fail_ok, "a failure-test root could not start");

    if fail_ok {
        defer tgpu.destroy(*fail_root);

        subject, subject_ok := tgpu.createUniform(*fail_root, float32, 1.0);

        if subject_ok {
            before := tgpu.rootLiveCount(*fail_root);
            items: [1] u8 = .[1];
            bad_schema := tgpu.Schema.{ stride = 3, align = 4 };
            _, buffer_ok := tgpu.createBuffer(*fail_root, bad_schema, items, .Vertex | .CopyDst);

            check(checks, failures, !buffer_ok && tgpu.rootLiveCount(*fail_root) == before,
                  "a failed buffer changed the live count to %", tgpu.rootLiveCount(*fail_root));

            layout := tgpu.bindGroupLayout(0, .Fragment, cast(u64) 16);
            _, group_ok := tgpu.createBindGroup(*fail_root,
                .[layout],
                .[tgpu.uniformEntry(0, subject.buffer, 0, cast(u64) 4)]);

            check(checks, failures, !group_ok && tgpu.rootLiveCount(*fail_root) == before,
                  "a failed bind group changed the live count to %", tgpu.rootLiveCount(*fail_root));

            _, pipeline_ok := tgpu.createRenderPipeline(*fail_root, .{
                vertex_buffer = triangle.vertex_buffer,
                vertex = tgpu.vertexFn(VERTEX_WGSL,
                                       uniforms = .[tgpu.capture("aspect", triangle.aspect)]),
                fragment = tgpu.fragmentFn(FRAGMENT_WGSL,
                                           uniforms = .[tgpu.capture("tint", triangle.tint)]),
                targets = .{ format = SMOKE_FORMAT },
            });

            check(checks, failures, !pipeline_ok && tgpu.rootLiveCount(*fail_root) == before,
                  "a failed cross-root pipeline changed the live count to %", tgpu.rootLiveCount(*fail_root));

            // A deliberately invalid explicit descriptor: the vertex stage has attributes but no
            // stride. The generated capture group is created first, so this also checks that its
            // rollback still happens after the pipeline build fails. The stage itself is valid
            // without a VertexInput struct, so the explicit descriptor is the only fault.
            invalid_attributes := WGPUVertexAttribute.[
                .{ format = .Float32x2, offset = 0, shaderLocation = 0 },
            ];
            _, partial_ok := tgpu.createRenderPipeline(*fail_root, .{
                attribs = .{ schema = tgpu.Schema.{ stride = 0, align = 4 }, attributes = invalid_attributes },
                vertex = tgpu.vertexFn("@vertex fn main() -> @builtin(position) vec4f { return vec4f(0.0, 0.0, 0.0, 1.0); }",
                                       uniforms = .[tgpu.capture("aspect", subject)]),
                fragment = tgpu.fragmentFn(COMPAT_FRAGMENT_WGSL),
                targets = .{ format = SMOKE_FORMAT },
            });

            check(checks, failures, !partial_ok && tgpu.rootLiveCount(*fail_root) == before,
                  "a partially built pipeline changed the live count to %", tgpu.rootLiveCount(*fail_root));

            check(checks, failures, tgpu.rootLiveCount(root) > 0,
                  "the main root lost records while the extra roots were tested");
        } else {
            check(checks, failures, false, "a failure-test uniform failed");
        }
    }
}
}
