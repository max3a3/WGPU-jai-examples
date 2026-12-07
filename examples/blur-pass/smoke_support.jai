// Offscreen targets, readback and presentation helpers for the blur smoke test.

#import "Basic";
#import "Extensions/WebGPU";

BLUR_SMOKE_FORMAT :: WGPUTextureFormat.RGBA8Unorm;

smoke_blur_target :: (root: *tgpu.Root, width, height: s32) -> texture: tgpu.Texture, success: bool {
    return tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = BLUR_SMOKE_FORMAT,
        usage = .RenderAttachment | .CopySrc,
        label = "blur smoke target",
    });
}

smoke_blur_read :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                    texture: tgpu.Texture, width, height: s32) -> [] u8 {
    return webgpu_read_texture(instance, device, root.queue, texture.native_texture, width, height);
}

// Draws the current B texture at one canvas aspect and returns tightly packed RGBA8 rows.
smoke_blur_present :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                       scene: *Blur_Scene, width, height: s32) -> [] u8 {
    target, created := smoke_blur_target(root, width, height);
    if !created return .[];
    defer tgpu.release(*target);

    if !write_blur_aspect(scene, width, height) return .[];
    if draw_blur(scene, target.native_view) != .Drawn {
        log_error("blur smoke: presentation draw failed");
        return .[];
    }

    return smoke_blur_read(instance, device, root, target, width, height);
}

smoke_blur_write_png :: (path: string, pixels: [] u8, width, height: s32,
                         checks: *s64, failures: *s64) {
    if path.count == 0 return;
    if pixels.count != width * height * 4 {
        check(checks, failures, false, "cannot write % from % bytes", path, pixels.count);
        return;
    }

    image := Image.{ width = width, height = height, format = .RGBA8, pixels = pixels };
    png := encode_png(image);
    defer array_free(png);
    check(checks, failures, write_entire_file(path, png.data, png.count), "could not write %", path);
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
