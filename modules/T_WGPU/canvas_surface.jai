// Surface capability and acquisition decisions, split from `canvas.jai` to keep both files under
// the module line limit. Nothing here touches canvas state.

// One stage of the surface acquisition mapping, tested separately from the native callers.
Acquire_Action :: enum {
    DRAW;
    SKIP;
    RECONFIGURE;
    FAIL;
}

acquisitionAction :: (status: WGPUSurfaceGetCurrentTextureStatus, has_texture: bool) -> action: Acquire_Action, suboptimal: bool {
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

// Uses an advertised preference when available, otherwise the existing automatic choice.
selectAlphaMode :: (caps: WGPUSurfaceCapabilities,
                    preferred: WGPUCompositeAlphaMode = .Auto) -> WGPUCompositeAlphaMode {
    if caps.alphaModeCount == 0 return .Auto;

    if preferred != .Auto {
        for 0..cast(s64) caps.alphaModeCount - 1 {
            if caps.alphaModes[it] == preferred return preferred;
        }
    }

    for 0..cast(s64) caps.alphaModeCount - 1 {
        if caps.alphaModes[it] == .Auto return .Auto;
    }

    return caps.alphaModes[0];
}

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
    if caps.presentModeCount > 0 {
        for 0..cast(s64) caps.presentModeCount - 1 {
            if caps.presentModes[it] == .Fifo return .Fifo;
        }

        return caps.presentModes[0];
    }

    return .Fifo;
}
