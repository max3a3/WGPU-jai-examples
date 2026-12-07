// A borrowed native surface configured for a fixed presentation format.
//
// The window, surface and adapter stay application-owned. The target tracks its own configuration
// and depth-independent format, reports zero-extent suspension separately from format rebuilds, and
// maps acquisition statuses without pretending a lost surface is a lost device.

Surface_Options :: struct {
    window: Window_Type;
    surface: WGPUSurface;
    adapter: WGPUAdapter;
    format: WGPUTextureFormat = .Undefined;
    alpha_mode: WGPUCompositeAlphaMode = .Opaque;
}

Surface_Status :: enum {
    READY;
    SUSPENDED;
    REBUILD_REQUIRED;
    FAILED;
}

Surface_Acquire_Action :: enum {
    DRAW;
    SKIP;
    RECONFIGURE;
    FAIL;
}

// The surface's configuration state. The renderer owns one of these; `device` borrows the current
// GPU context's device so a stale target is detected after a device change.
Surface_Target :: struct {
    window: Window_Type;
    surface: WGPUSurface;
    adapter: WGPUAdapter;
    device: WGPUDevice;
    format: WGPUTextureFormat;
    present_mode: WGPUPresentMode;
    alpha_mode: WGPUCompositeAlphaMode;
    alpha_preference: WGPUCompositeAlphaMode;
    width: s32;
    height: s32;
    configured: bool;
    owns_configuration: bool;
    needs_reconfigure: bool;
    check_format: bool;
    needs_rebuild: bool;
}

// Queries capabilities, configures the surface for `gpu`, and copies the selected presentation
// values into the context. A zero-sized window stays unconfigured for the next refresh.
init_surface :: (surface: *Surface_Target, gpu: *GPU_Context, options: Surface_Options) -> bool {
    if !gpu_context_live(gpu) return false;

    if options.window == INVALID_WINDOW || !options.surface || !options.adapter {
        log_error("OGPU: a surface target needs a window, surface and adapter");
        return false;
    }

    caps: WGPUSurfaceCapabilities;

    if wgpuSurfaceGetCapabilities(options.surface, options.adapter, *caps) != .Success {
        log_error("OGPU: could not query the surface capabilities");
        return false;
    }

    defer wgpuSurfaceCapabilitiesFreeMembers(caps);

    if !(caps.usages & .RenderAttachment) {
        log_error("OGPU: the surface cannot be used as a render attachment");
        return false;
    }

    if caps.formatCount == 0 || caps.presentModeCount == 0 {
        log_error("OGPU: the surface lists no usable formats or present modes");
        return false;
    }

    format := select_surface_format(caps, options.format);

    if format == .Undefined {
        log_error("OGPU: the surface does not support the requested format %", options.format);
        return false;
    }

    surface.window = options.window;
    surface.surface = options.surface;
    surface.adapter = options.adapter;
    surface.device = gpu.device;
    surface.format = format;
    surface.present_mode = select_present_mode(caps);
    surface.alpha_preference = options.alpha_mode;
    surface.alpha_mode = select_alpha_mode(caps, surface.alpha_preference);
    surface.width, surface.height = webgpu_window_size(options.window);
    surface.configured = false;
    surface.owns_configuration = false;
    surface.needs_reconfigure = false;
    surface.check_format = false;
    surface.needs_rebuild = false;

    if surface.width > 0 && surface.height > 0 surface_configure(surface);

    gpu.format = surface.format;
    gpu.alpha_mode = surface.alpha_mode;
    gpu.width = surface.width;
    gpu.height = surface.height;

    return true;
}

// Removes the configuration once. The borrowed window, surface, adapter and device are untouched.
destroy_surface :: (surface: *Surface_Target) {
    if !surface.surface return;

    if surface.owns_configuration wgpuSurfaceUnconfigure(surface.surface);

    surface.surface = null;
    surface.adapter = null;
    surface.device = null;
    surface.window = INVALID_WINDOW;
    surface.configured = false;
    surface.owns_configuration = false;
    surface.needs_reconfigure = false;
    surface.check_format = false;
    surface.needs_rebuild = false;
}

// Reads the framebuffer size and reconfigures when it moved. Zero extent suspends drawing; a lost
// surface re-checks capabilities, and a changed format asks the caller to rebuild pipelines.
surface_refresh_size :: (surface: *Surface_Target, gpu: *GPU_Context) -> width: s32, height: s32, status: Surface_Status {
    if !gpu_context_live(gpu) || !surface.surface || surface.device != gpu.device {
        log_error("OGPU: surface refresh without a live surface or matching device");
        return 0, 0, .FAILED;
    }

    if surface.needs_rebuild return 0, 0, .REBUILD_REQUIRED;

    width, height = webgpu_window_size(surface.window);

    if width <= 0 || height <= 0 {
        surface.width = width;
        surface.height = height;
        gpu.width = width;
        gpu.height = height;
        return 0, 0, .SUSPENDED;
    }

    if surface.check_format {
        surface.check_format = false;

        caps: WGPUSurfaceCapabilities;

        if wgpuSurfaceGetCapabilities(surface.surface, surface.adapter, *caps) != .Success {
            log_error("OGPU: could not re-query the surface capabilities");
            return 0, 0, .FAILED;
        }

        defer wgpuSurfaceCapabilitiesFreeMembers(caps);

        surface.alpha_mode = select_alpha_mode(caps, surface.alpha_preference);
        surface.needs_reconfigure = true;

        if !format_supported(caps, surface.format) {
            next := select_surface_format(caps, .Undefined);

            if next == .Undefined {
                log_error("OGPU: the recovered surface lists no usable formats");
                return 0, 0, .FAILED;
            }

            surface.format = next;
            surface.width = width;
            surface.height = height;
            surface.needs_rebuild = true;
            gpu.format = next;

            return 0, 0, .REBUILD_REQUIRED;
        }
    }

    if !surface.configured || surface.needs_reconfigure || width != surface.width || height != surface.height {
        surface.width = width;
        surface.height = height;
        surface_configure(surface);
        surface.needs_reconfigure = false;
    }

    gpu.format = surface.format;
    gpu.alpha_mode = surface.alpha_mode;
    gpu.width = width;
    gpu.height = height;

    return width, height, .READY;
}

// Acknowledges a format rebuild. The next refresh reconfigures with the new format.
surface_rebuild_complete :: (surface: *Surface_Target) {
    if !surface.surface return;

    surface.needs_rebuild = false;
    surface.check_format = false;
    surface.needs_reconfigure = true;
}

// Marks the surface for capability re-check and reconfiguration after a lost/outdated acquisition.
surface_lost :: (surface: *Surface_Target) {
    if !surface.surface return;

    surface.needs_reconfigure = true;
    surface.check_format = true;
}

// Acquires the next surface texture. Non-draw acquisitions release their texture.
surface_acquire :: (surface: *Surface_Target) -> texture: WGPUTexture, action: Surface_Acquire_Action, suboptimal: bool {
    if !surface.surface return null, .FAIL, false;

    frame: WGPUSurfaceTexture;
    wgpuSurfaceGetCurrentTexture(surface.surface, *frame);

    action, suboptimal = acquisition_action(frame.status, frame.texture != null);

    if action == .RECONFIGURE surface_lost(surface);

    if action != .DRAW {
        if frame.texture wgpuTextureRelease(frame.texture);
        return null, action, suboptimal;
    }

    return frame.texture, action, suboptimal;
}

// Presents the acquired image. A suboptimal acquisition still presents; the caller can ask the
// surface to reconfigure for the next frame.
surface_present :: (surface: *Surface_Target) -> bool {
    if !surface.surface {
        log_error("OGPU: present without a live surface");
        return false;
    }

    if wgpuSurfacePresent(surface.surface) != .Success {
        log_error("OGPU: presenting the surface failed");
        return false;
    }

    return true;
}

#scope_file

// The acquisition mapping, tested separately from the native callers.
acquisition_action :: (status: WGPUSurfaceGetCurrentTextureStatus, has_texture: bool) -> action: Surface_Acquire_Action, suboptimal: bool {
    action = .FAIL;

    if status == .SuccessOptimal {
        action = .DRAW;
    } else if status == .SuccessSuboptimal {
        action = .DRAW;
        suboptimal = true;
    } else if status == WEBGPU_SURFACE_OCCLUDED {
        action = .SKIP;
    } else if status == .Timeout {
        action = .SKIP;
    } else if status == .Outdated || status == .Lost {
        action = .RECONFIGURE;
    }

    if (status == .SuccessOptimal || status == .SuccessSuboptimal) && !has_texture action = .FAIL;

    return action, suboptimal;
}

surface_configure :: (surface: *Surface_Target) {
    if surface.width <= 0 || surface.height <= 0 return;

    config: WGPUSurfaceConfiguration;
    config.device = surface.device;
    config.format = surface.format;
    config.usage = .RenderAttachment;
    config.width = cast(u32) surface.width;
    config.height = cast(u32) surface.height;
    config.presentMode = surface.present_mode;
    config.alphaMode = surface.alpha_mode;

    wgpuSurfaceConfigure(surface.surface, *config);

    surface.configured = true;
    surface.owns_configuration = true;
}

// Uses the advertised alpha preference when present, then Auto, then the first advertised mode.
select_alpha_mode :: (caps: WGPUSurfaceCapabilities,
                      preferred: WGPUCompositeAlphaMode) -> WGPUCompositeAlphaMode {
    if caps.alphaModeCount == 0 return .Auto;

    for 0..cast(s64) caps.alphaModeCount - 1 {
        if caps.alphaModes[it] == preferred return preferred;
    }

    for 0..cast(s64) caps.alphaModeCount - 1 {
        if caps.alphaModes[it] == .Auto return .Auto;
    }

    return caps.alphaModes[0];
}

// Prefers a non-sRGB format, matching the native examples' presentation choice.
select_surface_format :: (caps: WGPUSurfaceCapabilities, requested: WGPUTextureFormat) -> WGPUTextureFormat {
    if caps.formatCount == 0 return .Undefined;

    if requested != .Undefined {
        for 0..cast(s64) caps.formatCount - 1 {
            if caps.formats[it] == requested return requested;
        }

        return .Undefined;
    }

    for 0..cast(s64) caps.formatCount - 1 {
        if !webgpu_format_is_srgb(caps.formats[it]) return caps.formats[it];
    }

    return caps.formats[0];
}

format_supported :: (caps: WGPUSurfaceCapabilities, format: WGPUTextureFormat) -> bool {
    for 0..cast(s64) caps.formatCount - 1 {
        if caps.formats[it] == format return true;
    }

    return false;
}

select_present_mode :: (caps: WGPUSurfaceCapabilities) -> WGPUPresentMode {
    for 0..cast(s64) caps.presentModeCount - 1 {
        if caps.presentModes[it] == .Fifo return .Fifo;
    }

    return caps.presentModes[0];
}
