// Frame targets, readback and pixel helpers for the cubes smoke test. Loaded after `cubes.jai`.
#import "Basic";
#import "Extensions/WebGPU";

SMOKE_FORMAT :: WGPUTextureFormat.RGBA8Unorm;

// The multisampled colour and depth targets plus a single-sample texture the frame resolves into
// so it can be read back.
Smoke_Frame :: struct {
    cubes: Cubes_Targets;
    readable: tgpu.Texture;
    width: s32;
    height: s32;
}

make_frame :: (root: *tgpu.Root, width, height: s32) -> frame: Smoke_Frame, success: bool {
    frame.width = width;
    frame.height = height;
    frame.cubes, success = create_cubes_targets(root, width, height, SMOKE_FORMAT);

    if !success return .{}, false;

    frame.readable, success = tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = SMOKE_FORMAT,
        usage = .RenderAttachment | .CopySrc,
        label = "cubes readable resolve target",
    });

    if !success return .{}, false;

    return frame, true;
}

release_frame :: (frame: *Smoke_Frame) {
    tgpu.release(*frame.readable);
    release_cubes_targets(*frame.cubes);
}

smoke_render :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, scene: *Cubes_Scene,
                 frame: *Smoke_Frame, order: [] s32, clear: WGPUColor) -> [] u8 {
    if draw_cubes(scene, *frame.cubes, order, clear, resolve_view = frame.readable.native_view) != .Drawn {
        log_error("cubes smoke: draw failed");
        return .[];
    }

    return webgpu_read_texture(instance, device, root.queue, frame.readable.native_texture,
                               frame.width, frame.height);
}

pixel_at :: (pixels: [] u8, width: s64, x: s64, y: s64) -> [4] s32 {
    base := (y * width + x) * 4;

    return .[cast(s32) pixels[base], cast(s32) pixels[base + 1], cast(s32) pixels[base + 2], cast(s32) pixels[base + 3]];
}

pixel_matches :: (pixel: [4] s32, rgb: [3] s32, tolerance: s32) -> bool {
    return abs(pixel[0] - rgb[0]) <= tolerance &&
           abs(pixel[1] - rgb[1]) <= tolerance &&
           abs(pixel[2] - rgb[2]) <= tolerance &&
           abs(pixel[3] - 255) <= tolerance;
}

pixel_near :: (pixels: [] u8, base: s64, rgb: [3] s32, tolerance: s32) -> bool {
    return near(cast(s32) pixels[base], rgb[0], tolerance) &&
           near(cast(s32) pixels[base + 1], rgb[1], tolerance) &&
           near(cast(s32) pixels[base + 2], rgb[2], tolerance) &&
           near(cast(s32) pixels[base + 3], 255, tolerance);
}

near :: (value, expected, tolerance: s64) -> bool {
    return abs(value - expected) <= tolerance;
}
