// A root-free offscreen colour attachment for smoke fixtures and later render targets.
//
// The target owns its texture and view; the renderer only borrows it for a pass.

Offscreen_Options :: struct {
    width: s32;
    height: s32;
    format: WGPUTextureFormat = .RGBA8Unorm;
    readback := true;
}

Offscreen_Target :: struct {
    texture: WGPUTexture;
    view: WGPUTextureView;
    width: s32;
    height: s32;
    format: WGPUTextureFormat;
}

// Creates a render-attachment texture and its view. `readback` adds copy-source usage.
create_offscreen_target :: (gpu: *GPU_Context, options: Offscreen_Options) -> target: Offscreen_Target, success: bool {
    if !gpu_context_live(gpu) return .{}, false;

    if options.width <= 0 || options.height <= 0 {
        log_error("OGPU: an offscreen target needs a positive size, got % x %", options.width, options.height);
        return .{}, false;
    }

    if options.format == .Undefined {
        log_error("OGPU: an offscreen target needs a colour format");
        return .{}, false;
    }

    usage := WGPUTextureUsage.RenderAttachment;
    if options.readback usage |= .CopySrc;

    desc: WGPUTextureDescriptor;
    desc.label = to_string_view("ogpu offscreen colour");
    desc.usage = usage;
    desc.dimension = ._2D;
    desc.size = .{ width = cast(u32) options.width, height = cast(u32) options.height, depthOrArrayLayers = 1 };
    desc.format = options.format;
    desc.mipLevelCount = 1;
    desc.sampleCount = 1;

    texture := wgpuDeviceCreateTexture(gpu.device, *desc);

    if !texture {
        log_error("OGPU: the device could not create a % x % offscreen target", options.width, options.height);
        return .{}, false;
    }

    view := wgpuTextureCreateView(texture, null);

    if !view {
        wgpuTextureRelease(texture);
        log_error("OGPU: could not create the offscreen target view");
        return .{}, false;
    }

    target.texture = texture;
    target.view = view;
    target.width = options.width;
    target.height = options.height;
    target.format = options.format;

    return target, true;
}

// Releases the view and texture. Repeated destruction is safe.
destroy_offscreen_target :: (target: *Offscreen_Target) {
    if target.view wgpuTextureViewRelease(target.view);
    if target.texture wgpuTextureRelease(target.texture);

    target.view = null;
    target.texture = null;
    target.width = 0;
    target.height = 0;
}
