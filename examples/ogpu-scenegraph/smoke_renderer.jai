// Retained renderer clear/depth/recovery regression checks.

OGPU_SMOKE_FORMAT :: WGPUTextureFormat.RGBA8Unorm;

run_renderer_smoke :: () -> bool {
    checks, failures: s64;

    instance := wgpuCreateInstance(null);

    if !instance {
        log_error("ogpu smoke: could not create a WebGPU instance");
        return false;
    }

    defer wgpuInstanceRelease(instance);

    adapter := webgpu_request_adapter(instance);

    if !adapter {
        log_error("ogpu smoke: no GPU adapter");
        return false;
    }

    defer wgpuAdapterRelease(adapter);

    device := support.request_device(instance, adapter);

    if !device {
        log_error("ogpu smoke: could not create a WebGPU device");
        return false;
    }

    defer wgpuDeviceRelease(device);

    queue := wgpuDeviceGetQueue(device);
    defer wgpuQueueRelease(queue);
    wgpuDevicePushErrorScope(device, .Validation);

    renderer: ogpu.Renderer;
    created := ogpu.init_renderer(*renderer, .{
        device = device,
        queue = queue,
        format = OGPU_SMOKE_FORMAT,
        depth = true,
        clear_color = .{ r = 0.25, g = 0.5, b = 0.75, a = 1.0 },
    });

    renderer_check(*checks, *failures, created, "could not initialize the offscreen renderer");

    if created {
        renderer_check(*checks, *failures, ogpu.renderer_format(*renderer) == OGPU_SMOKE_FORMAT,
              "the offscreen format was not adopted");

        first, first_ok := ogpu.create_offscreen_target(*renderer.gpu, .{ width = 64, height = 48 });

        if first_ok {
            renderer_check(*checks, *failures, ogpu.renderer_clear_target(*renderer, *first) == .DRAWN,
                  "the first clear did not draw");
            renderer_check(*checks, *failures, renderer.depth_width == 64 && renderer.depth_height == 48,
                  "the depth attachment is % x %, expected 64 x 48", renderer.depth_width, renderer.depth_height);
            renderer_check(*checks, *failures, ogpu.renderer_width(*renderer) == 64 && ogpu.renderer_height(*renderer) == 48,
                  "the context did not adopt the offscreen size");

            pixels := read_target(instance, device, queue, *first);
            defer array_free(pixels);
            mismatches := color_mismatches(pixels, 64, 48, .{ r = 0.25, g = 0.5, b = 0.75, a = 1.0 }, 1);
            renderer_check(*checks, *failures, pixels.count == 64 * 48 * 4,
                  "the first readback has % bytes", pixels.count);
            renderer_check(*checks, *failures, mismatches == 0,
                  "the first clear differs from the requested colour at % channels", mismatches);

            zero := *first;
            zero.width = 0;
            zero.height = 0;
            renderer_check(*checks, *failures, ogpu.renderer_clear_target(*renderer, zero) == .SUSPENDED,
                  "a zero-extent clear was not suspended");

            // First resize: 32 x 20 with a new colour.
            second, second_ok := ogpu.create_offscreen_target(*renderer.gpu, .{ width = 32, height = 20 });

            if second_ok {
                defer ogpu.destroy_offscreen_target(*second);
                renderer_check(*checks, *failures, ogpu.renderer_resize(*renderer, 32, 20),
                      "the first resize failed");
                renderer_check(*checks, *failures, renderer.depth_width == 32 && renderer.depth_height == 20,
                      "the first resize kept a % x % depth attachment", renderer.depth_width, renderer.depth_height);
                ogpu.renderer_set_clear_color(*renderer, .{ r = 0.1, g = 0.2, b = 0.3, a = 1.0 });
                renderer_check(*checks, *failures, ogpu.renderer_clear_target(*renderer, *second) == .DRAWN,
                      "the first resize clear did not draw");

                pixels_second := read_target(instance, device, queue, *second);
                defer array_free(pixels_second);
                mismatches_second := color_mismatches(pixels_second, 32, 20, .{ r = 0.1, g = 0.2, b = 0.3, a = 1.0 }, 1);
                renderer_check(*checks, *failures, mismatches_second == 0,
                      "the first resize differs at % channels", mismatches_second);

                // Second resize: 17 x 9 with a third colour.
                third, third_ok := ogpu.create_offscreen_target(*renderer.gpu, .{ width = 17, height = 9 });

                if third_ok {
                    defer ogpu.destroy_offscreen_target(*third);
                    renderer_check(*checks, *failures, ogpu.renderer_resize(*renderer, 17, 9),
                          "the second resize failed");
                    renderer_check(*checks, *failures, renderer.depth_width == 17 && renderer.depth_height == 9,
                          "the second resize kept a % x % depth attachment", renderer.depth_width, renderer.depth_height);
                    ogpu.renderer_set_clear_color(*renderer, .{ r = 0.9, g = 0.1, b = 0.2, a = 1.0 });
                    renderer_check(*checks, *failures, ogpu.renderer_clear_target(*renderer, *third) == .DRAWN,
                          "the second resize clear did not draw");

                    pixels_third := read_target(instance, device, queue, *third);
                    defer array_free(pixels_third);
                    mismatches_third := color_mismatches(pixels_third, 17, 9, .{ r = 0.9, g = 0.1, b = 0.2, a = 1.0 }, 1);
                    renderer_check(*checks, *failures, mismatches_third == 0,
                          "the second resize differs at % channels", mismatches_third);

                    // Surface recovery keeps the generation and drawing; device loss stops both.
                    generation := ogpu.renderer_generation(*renderer);
                    ogpu.renderer_report_surface_lost(*renderer);
                    renderer_check(*checks, *failures, ogpu.renderer_generation(*renderer) == generation,
                          "a surface recovery advanced the device generation");
                    renderer_check(*checks, *failures, ogpu.renderer_clear_target(*renderer, *third) == .DRAWN,
                          "drawing stopped after a surface recovery");

                    ogpu.renderer_report_device_lost(*renderer);
                    renderer_check(*checks, *failures, ogpu.renderer_generation(*renderer) == generation + 1,
                          "a device loss did not advance the generation");
                    renderer_check(*checks, *failures, ogpu.renderer_clear_target(*renderer, *third) == .DEVICE_LOST,
                          "a draw survived a device loss");
                    renderer_check(*checks, *failures, renderer.depth_view == null,
                          "device loss kept the dead depth attachment");
                } else {
                    renderer_check(*checks, *failures, false, "could not create the second resize target");
                }
            } else {
                renderer_check(*checks, *failures, false, "could not create the first resize target");
            }

            ogpu.destroy_offscreen_target(*first);
        } else {
            renderer_check(*checks, *failures, false, "could not create the first offscreen target");
        }

        ogpu.destroy_renderer(*renderer);
    }

    // A failed partial initialization must release everything it acquired.
    uninitialized: ogpu.Renderer;
    renderer_check(*checks, *failures, !ogpu.init_renderer(*uninitialized, .{ device = device, queue = queue }),
          "an offscreen renderer without a format was initialized");

    error_type, message := webgpu_pop_error_scope(instance, device);
    renderer_check(*checks, *failures, error_type == .NoError,
          "WebGPU validation reported %: %", error_type, message);

    print("ogpu renderer regression: % checks, % failed\n", checks, failures);
    return failures == 0;
}

#scope_file

read_target :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                target: *ogpu.Offscreen_Target) -> [] u8 {
    return webgpu_read_texture(instance, device, queue, target.texture, target.width, target.height);
}

// Counts channels that differ from the requested clear colour by more than `tolerance`.
color_mismatches :: (pixels: [] u8, width, height: s32, color: WGPUColor, tolerance: s32) -> s64 {
    if pixels.count != cast(s64) width * height * 4 return -1;

    expected: [4] s32;
    expected[0] = quantize(color.r);
    expected[1] = quantize(color.g);
    expected[2] = quantize(color.b);
    expected[3] = quantize(color.a);

    mismatches: s64;

    for index: 0..pixels.count - 1 {
        if abs(cast(s32) pixels[index] - expected[index % 4]) > tolerance mismatches += 1;
    }

    return mismatches;
}

quantize :: (value: float64) -> s32 {
    return cast(s32) (value * 255.0 + 0.5);
}

renderer_check :: (checks: *s64, failures: *s64, ok: bool, message: string, args: ..Any) {
    checks.* += 1;
    if ok return;

    failures.* += 1;
    print("FAIL: %\n", tprint(message, ..args));
}
