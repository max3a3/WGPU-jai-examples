// Offscreen confetti checks. Build with:
//   jaic -import_dir modules examples/confetti/smoke.jai -exe confetti_smoke
#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "File";
#import "Extensions/WebGPU";
#import "Extensions/Image";
#load "confetti.jai";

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

    print("confetti smoke memory: % allocations, % bytes leaked\n", count, bytes);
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
            print("usage: confetti_smoke [--png PATH]\n");
            return 2;
        }
    }

    if !run_smoke(png_path) return 1;
    return 0;
}

run_smoke :: (png_path: string) -> bool {
    checks, failures: s64;

    instance := wgpuCreateInstance(null);

    if !instance {
        log_error("confetti smoke: could not create a WebGPU instance");
        return false;
    }

    defer wgpuInstanceRelease(instance);

    adapter := webgpu_request_adapter(instance);

    if !adapter {
        log_error("confetti smoke: no GPU adapter");
        return false;
    }

    defer wgpuAdapterRelease(adapter);

    device := webgpu_request_device(instance, adapter);

    if !device {
        log_error("confetti smoke: could not create a device");
        return false;
    }

    defer wgpuDeviceRelease(device);

    wgpuDevicePushErrorScope(device, .Validation);

    root, root_ok := tgpu.initFromDevice(device);

    if !root_ok return false;

    defer tgpu.destroy(*root);

    confetti, confetti_ok := create_confetti(*root, SMOKE_FORMAT, 0xC0FFEE);

    if !confetti_ok return false;

    // The instanced render stream uses the live storage buffer, so this also checks the pipeline.
    if !smoke_render_grid(instance, device, *root, *confetti, *checks, *failures, png_path.count > 0, png_path) return false;

    // The compute pass reads and writes the same allocation the render stage fetches.
    if !smoke_compute_update(instance, device, *root, *confetti, *checks, *failures) return false;

    // A reset writes new packed records through the same path as initialization.
    if !smoke_reset(instance, device, *root, *confetti, *checks, *failures) return false;

    // The full loop: reset, advance the compute stage as the window would, then render.
    if !smoke_animation(instance, device, *root, *confetti, *checks, *failures) return false;

    error_type, message := webgpu_pop_error_scope(instance, device);

    check(*checks, *failures, error_type == .NoError, "WebGPU reported %: %", error_type, message);

    print("confetti smoke: % checks, % failed\n", checks, failures);

    return failures == 0;
}

// Writes a deterministic grid of resting particles, draws the offscreen frame, and checks the
// coverage and the exact palette colours.
smoke_render_grid :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, confetti: *Confetti,
                      checks: *s64, failures: *s64, write_png: bool, png_path := "") -> bool {
    if !smoke_write_grid(root, confetti) {
        check(checks, failures, false, "could not write the grid particles");
        return false;
    }

    texture, texture_ok := create_offscreen_texture(device, SMOKE_WIDTH, SMOKE_HEIGHT);

    if !texture_ok {
        check(checks, failures, false, "could not create the offscreen texture");
        return false;
    }

    defer wgpuTextureRelease(texture);

    view := wgpuTextureCreateView(texture, null);

    if !view {
        check(checks, failures, false, "could not create the offscreen view");
        return false;
    }

    defer wgpuTextureViewRelease(view);

    target := tgpu.withColorAttachment(confetti.draw_state, .{ view = view });
    outcome := tgpu.draw(target, 4, PARTICLE_AMOUNT);

    check(checks, failures, outcome == .Drawn, "the confetti draw returned %", outcome);

    pixels := webgpu_read_texture(instance, device, root.queue, texture, SMOKE_WIDTH, SMOKE_HEIGHT);

    defer array_free(pixels);

    if !check(checks, failures, pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4, "the frame has % bytes", pixels.count) {
        return false;
    }

    corner := pixel_at(pixels, SMOKE_WIDTH, 2, 2);
    check(checks, failures, corner[0] == 0 && corner[1] == 0 && corner[2] == 0 && corner[3] == 0,
          "the corner is (%, %, %, %), expected transparent black", corner[0], corner[1], corner[2], corner[3]);

    drawn, palette_ok, bounds_width, bounds_height := smoke_scan_frame(pixels, SMOKE_WIDTH, SMOKE_HEIGHT);

    check(checks, failures, drawn > 500, "% pixels were drawn, expected a covered frame", drawn);
    check(checks, failures, palette_ok, "every drawn pixel must use a palette colour with full alpha");
    check(checks, failures, bounds_width > 200 && bounds_height > 90,
          "the drawn bounds are % x %, expected most of the 320 x 200 frame", bounds_width, bounds_height);

    if write_png {
        image := Image.{ width = SMOKE_WIDTH, height = SMOKE_HEIGHT, format = .RGBA8, pixels = pixels };
        png := encode_png(image);

        defer array_free(png);

        check(checks, failures, write_entire_file(png_path, png.data, png.count), "could not write %", png_path);
    }

    return true;
}

// The kernel adds the sway term only: velocity and delta_time are zero and the seed is zero.
smoke_compute_update :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, confetti: *Confetti,
                         checks: *s64, failures: *s64) -> bool {
    if !smoke_write_resting(root, confetti) {
        check(checks, failures, false, "could not write the resting particles");
        return false;
    }

    // cos(0) / 500 = 0.002, sin(0) = 0.
    if !check(checks, failures, update_confetti(confetti, root, 0.0, 0.0), "the compute dispatch failed") return false;

    bytes := confetti_read_buffer(instance, device, root.queue, confetti.particles.buffer.native_buffer,
                                  confetti.particles.buffer.byte_size);

    defer array_free(bytes);

    if !check(checks, failures, bytes.count == cast(s64) confetti.particles.buffer.byte_size,
              "the particle readback has % bytes", bytes.count) return false;

    for index: s64.[0, 1, PARTICLE_AMOUNT - 1] {
        base := index * 24;
        expected_x := smoke_grid_x(index);
        expected_y := smoke_grid_y(index) + 0.002;

        check(checks, failures, smoke_close(confetti_float(bytes, base), expected_x),
              "particle % x is % expected %", index, confetti_float(bytes, base), expected_x);
        check(checks, failures, smoke_close(confetti_float(bytes, base + 4), expected_y),
              "particle % y is % expected %", index, confetti_float(bytes, base + 4), expected_y);

        // Velocity and seed are unchanged by the kernel.
        check(checks, failures, confetti_float(bytes, base + 8) == 0.0 && confetti_float(bytes, base + 12) == 0.0,
              "particle % velocity changed to (%, %)", index, confetti_float(bytes, base + 8), confetti_float(bytes, base + 12));
        check(checks, failures, confetti_float(bytes, base + 16) == 0.0,
              "particle % seed changed to %", index, confetti_float(bytes, base + 16));
    }

    return true;
}

// Simulates the window loop: reset, dispatch the particle update frame by frame, then draw and
// check that the fallen confetti still fills the frame with palette colours.
smoke_animation :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, confetti: *Confetti,
                    checks: *s64, failures: *s64) -> bool {
    if !check(checks, failures, randomize_positions(confetti, root), "the animation reset failed") return false;

    for frame: 0..89 {
        if !update_confetti(confetti, root, 16.0, cast(float32) (frame * 16)) {
            check(checks, failures, false, "animation dispatch % failed", frame);
            return false;
        }
    }

    texture, texture_ok := create_offscreen_texture(device, SMOKE_WIDTH, SMOKE_HEIGHT);

    if !check(checks, failures, texture_ok, "could not create the animation texture") return false;

    defer wgpuTextureRelease(texture);

    view := wgpuTextureCreateView(texture, null);

    if !check(checks, failures, view != null, "could not create the animation view") return false;

    defer wgpuTextureViewRelease(view);

    target := tgpu.withColorAttachment(confetti.draw_state, .{ view = view });
    outcome := tgpu.draw(target, 4, PARTICLE_AMOUNT);

    if !check(checks, failures, outcome == .Drawn, "the animated draw returned %", outcome) return false;

    pixels := webgpu_read_texture(instance, device, root.queue, texture, SMOKE_WIDTH, SMOKE_HEIGHT);

    defer array_free(pixels);

    if !check(checks, failures, pixels.count == SMOKE_WIDTH * SMOKE_HEIGHT * 4, "the animated frame has % bytes", pixels.count) return false;

    drawn, palette_ok, bounds_width, bounds_height := smoke_scan_frame(pixels, SMOKE_WIDTH, SMOKE_HEIGHT);

    check(checks, failures, drawn > 200, "% pixels are visible after 90 frames, expected fallen confetti", drawn);
    check(checks, failures, palette_ok, "every animated pixel must use a palette colour with full alpha");
    check(checks, failures, bounds_width > 100 && bounds_height > 40,
          "the animated bounds are % x %", bounds_width, bounds_height);

    return true;
}

smoke_reset :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, confetti: *Confetti,
                checks: *s64, failures: *s64) -> bool {
    if !check(checks, failures, randomize_positions(confetti, root), "the particle reset failed") return false;

    bytes := confetti_read_buffer(instance, device, root.queue, confetti.particles.buffer.native_buffer,
                                  confetti.particles.buffer.byte_size);

    defer array_free(bytes);

    if !check(checks, failures, bytes.count == cast(s64) confetti.particles.buffer.byte_size,
              "the reset readback has % bytes", bytes.count) return false;

    x := confetti_float(bytes, 0);
    y := confetti_float(bytes, 4);
    velocity_y := confetti_float(bytes, 12);
    seed := confetti_float(bytes, 16);

    check(checks, failures, x >= -1.0 && x <= 1.0, "the reset x is %, expected -1..1", x);
    check(checks, failures, y >= 1.0 && y <= 3.0, "the reset y is %, expected 1..3 (above the view)", y);
    check(checks, failures, velocity_y < 0.0, "the reset vertical velocity is %, expected downward", velocity_y);
    check(checks, failures, seed >= 0.0 && seed <= 1.0, "the reset seed is %, expected 0..1", seed);

    return true;
}

// --- Helpers ------------------------------------------------------------------------------------

check :: (checks: *s64, failures: *s64, ok: bool, message: string, args: ..Any) -> bool {
    checks.* += 1;

    if ok return true;

    failures.* += 1;
    print("FAIL: %\n", tprint(message, ..args));

    return false;
}

// A 20 x 10 grid of resting particles spread across the view.
smoke_write_grid :: (root: *tgpu.Root, confetti: *Confetti) -> bool {
    values: [PARTICLE_AMOUNT] ParticleData;

    for index: 0..PARTICLE_AMOUNT - 1 {
        values[index].position = float32.[smoke_grid_x(index), smoke_grid_y(index)];
        values[index].velocity = float32.[0.0, 0.0];
        values[index].seed = 0.0;
    }

    return tgpu.write(root, confetti.particles, values);
}

smoke_write_resting :: (root: *tgpu.Root, confetti: *Confetti) -> bool {
    return smoke_write_grid(root, confetti);
}

smoke_grid_column :: (index: s64) -> s64 {
    return index % 20;
}

smoke_grid_row :: (index: s64) -> s64 {
    return index / 20;
}

smoke_grid_x :: (index: s64) -> float32 {
    return -0.9 + 1.8 * cast(float32) smoke_grid_column(index) / 19.0;
}

smoke_grid_y :: (index: s64) -> float32 {
    return -0.9 + 1.8 * cast(float32) smoke_grid_row(index) / 9.0;
}

// Returns the drawn pixel count, whether each drawn pixel is an opaque palette colour, and the
// bounding box of drawn pixels.
smoke_scan_frame :: (pixels: [] u8, width, height: s32) -> drawn: s64, palette_ok: bool, bounds_width: s64, bounds_height: s64 {
    min_x: s64 = width;
    min_y: s64 = height;
    max_x: s64 = -1;
    max_y: s64 = -1;

    palette_ok = true;

    for y: 0..cast(s64) height - 1 {
        for x: 0..cast(s64) width - 1 {
            base := (y * width + x) * 4;
            red := cast(s32) pixels[base];
            green := cast(s32) pixels[base + 1];
            blue := cast(s32) pixels[base + 2];
            alpha := cast(s32) pixels[base + 3];

            if alpha == 0 continue;

            drawn += 1;

            if alpha != 255 || !smoke_palette_has(red, green, blue) palette_ok = false;

            if x < min_x min_x = x;
            if x > max_x max_x = x;
            if y < min_y min_y = y;
            if y > max_y max_y = y;
        }
    }

    if max_x < min_x || max_y < min_y return drawn, palette_ok, 0, 0;

    return drawn, palette_ok, max_x - min_x + 1, max_y - min_y + 1;
}

smoke_palette_has :: (red, green, blue: s32) -> bool {
    for color: COLOR_PALETTE {
        if cast(s32) color.r == red && cast(s32) color.g == green && cast(s32) color.b == blue return true;
    }

    return false;
}

pixel_at :: (pixels: [] u8, width: s64, x: s64, y: s64) -> [4] s32 {
    base := (y * width + x) * 4;

    return .[cast(s32) pixels[base], cast(s32) pixels[base + 1], cast(s32) pixels[base + 2], cast(s32) pixels[base + 3]];
}

confetti_float :: (bytes: [] u8, offset: s64) -> float32 {
    return (cast(*float32) (bytes.data + offset)).*;
}

smoke_close :: (a, b: float32) -> bool {
    difference := a - b;
    if difference < 0 difference = -difference;
    return difference <= 0.0001;
}

create_offscreen_texture :: (device: WGPUDevice, width, height: s32) -> texture: WGPUTexture, success: bool {
    desc: WGPUTextureDescriptor;
    desc.label = to_string_view("confetti offscreen");
    desc.usage = .RenderAttachment | .CopySrc;
    desc.dimension = ._2D;
    desc.size = .{ width = cast(u32) width, height = cast(u32) height, depthOrArrayLayers = 1 };
    desc.format = SMOKE_FORMAT;
    desc.mipLevelCount = 1;
    desc.sampleCount = 1;

    texture = wgpuDeviceCreateTexture(device, *desc);

    if !texture return null, false;

    return texture, true;
}

confetti_read_buffer :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue, buffer: WGPUBuffer, byte_size: u64) -> [] u8 {
    desc: WGPUBufferDescriptor;
    desc.label = to_string_view("confetti readback");
    desc.usage = .MapRead | .CopyDst;
    desc.size = byte_size;

    staging := wgpuDeviceCreateBuffer(device, *desc);

    if !staging return .[];

    defer wgpuBufferRelease(staging);

    encoder := wgpuDeviceCreateCommandEncoder(device, null);

    if !encoder return .[];

    defer wgpuCommandEncoderRelease(encoder);

    wgpuCommandEncoderCopyBufferToBuffer(encoder, buffer, 0, staging, 0, byte_size);

    commands := wgpuCommandEncoderFinish(encoder, null);

    if !commands return .[];

    defer wgpuCommandBufferRelease(commands);

    wgpuQueueSubmit(queue, 1, *commands);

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
