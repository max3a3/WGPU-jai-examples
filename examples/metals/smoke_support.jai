// Offscreen targets, readback and pixel helpers for the Metals smoke. Loaded after `metals.jai`.
#import "Basic";
#import "Extensions/WebGPU";

SMOKE_FORMAT :: WGPUTextureFormat.RGBA8Unorm;
METALS_CLEAR_RGB :: s32.[15, 15, 20];

Metals_Frame :: struct {
    color: tgpu.Texture;
    depth: Metals_Depth;
    width: s32;
    height: s32;
}

make_metals_color :: (root: *tgpu.Root, width, height: s32) -> texture: tgpu.Texture, success: bool {
    texture, success = tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = SMOKE_FORMAT,
        usage = .RenderAttachment | .CopySrc,
        label = "metals smoke colour",
    });
    return texture, success;
}

make_metals_frame :: (root: *tgpu.Root, width, height: s32) -> frame: Metals_Frame, success: bool {
    frame.width = width;
    frame.height = height;
    frame.color, success = make_metals_color(root, width, height);
    if !success return .{}, false;
    frame.depth, success = create_metals_depth(root, width, height);
    if !success {
        tgpu.release(*frame.color);
        return .{}, false;
    }
    return frame, true;
}

release_metals_frame :: (frame: *Metals_Frame) {
    release_metals_depth(*frame.depth);
    tgpu.release(*frame.color);
    frame.width = 0;
    frame.height = 0;
}

// Exercises the same per-size depth recreation as the window while replacing the readable colour
// target to match the new framebuffer dimensions.
resize_metals_frame :: (root: *tgpu.Root, frame: *Metals_Frame, width, height: s32) -> bool {
    if frame.color.root && frame.width == width && frame.height == height return true;

    tgpu.release(*frame.color);
    frame.color = .{};
    if !recreate_metals_depth(root, *frame.depth, width, height) return false;

    color, created := make_metals_color(root, width, height);
    if !created return false;
    frame.color = color;
    frame.width = width;
    frame.height = height;
    return true;
}

metals_smoke_render :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                        scene: *Metals_Scene, frame: *Metals_Frame) -> [] u8 {
    if draw_metals_checked(instance, device, scene, *frame.depth, frame.color.native_view) != .Drawn {
        log_error("metals smoke: draw failed");
        return .[];
    }
    return webgpu_read_texture(instance, device, root.queue, frame.color.native_texture,
                               frame.width, frame.height);
}

metals_pixel_at :: (pixels: [] u8, width: s64, x: s64, y: s64) -> [4] s32 {
    base := (y * width + x) * 4;
    return .[cast(s32) pixels[base], cast(s32) pixels[base + 1], cast(s32) pixels[base + 2],
             cast(s32) pixels[base + 3]];
}

metals_pixel_matches :: (pixel: [4] s32, rgb: [3] s32, tolerance: s32) -> bool {
    return abs(pixel[0] - rgb[0]) <= tolerance &&
           abs(pixel[1] - rgb[1]) <= tolerance &&
           abs(pixel[2] - rgb[2]) <= tolerance &&
           abs(pixel[3] - 255) <= tolerance;
}

metals_pixel_near :: (pixels: [] u8, base: s64, rgb: [3] s32, tolerance: s32) -> bool {
    return metals_near(cast(s32) pixels[base], rgb[0], tolerance) &&
           metals_near(cast(s32) pixels[base + 1], rgb[1], tolerance) &&
           metals_near(cast(s32) pixels[base + 2], rgb[2], tolerance) &&
           metals_near(cast(s32) pixels[base + 3], 255, tolerance);
}

metals_near :: (value, expected, tolerance: s64) -> bool {
    return abs(value - expected) <= tolerance;
}
