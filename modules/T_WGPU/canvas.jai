// What a native canvas context needs. The window, surface and adapter are borrowed; the device
// comes from the root. `format` may be left Undefined to use the same non-sRGB preference as the
// earlier milestones. `alpha_mode` defaults to Auto; an advertised preference is selected when
// available and retained for surface-capability recovery.
Context_Options :: struct {
    window: Window_Type;
    surface: WGPUSurface;
    adapter: WGPUAdapter;
    format: WGPUTextureFormat = .Undefined;
    alpha_mode: WGPUCompositeAlphaMode = .Auto;
}

// Root-owned mutable state for a presentation surface. The context handle resolves to this through
// its root record, so resize, recovery, draws and teardown all see the same values.
Canvas_State :: struct {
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

// A presentation surface configured for a root. The root owns the record and its state; release or
// root destruction unconfigures the surface once.
Canvas_Context :: struct {
    root: *Root;
    record: s64 = -1;
}

Context_Size_Status :: enum {
    READY;
    SUSPENDED;
    REBUILD_REQUIRED;
    FAILED;
}

// One stage of the surface acquisition mapping is in `canvas_surface.jai`.

// Configures a native canvas context for `root`.
//
// The window, surface and adapter stay application-owned. The context validates that the surface
// can be a render attachment, chooses and exposes the configured format, and configures the
// surface when the window already has a drawable size. A minimized or not-yet-sized window is
// registered unconfigured for `contextRefreshSize` to finish later.
configureContext :: (root: *Root, options: Context_Options) -> canvas: Canvas_Context, success: bool {
    if !root_open(root) return .{}, false;

    if options.window == INVALID_WINDOW || !options.surface || !options.adapter {
        log_error("TypeGPU: configureContext needs a window, surface and adapter");
        return .{}, false;
    }

    caps: WGPUSurfaceCapabilities;

    if wgpuSurfaceGetCapabilities(options.surface, options.adapter, *caps) != .Success {
        log_error("TypeGPU: could not query the surface capabilities");
        return .{}, false;
    }

    defer wgpuSurfaceCapabilitiesFreeMembers(caps);

    if !(caps.usages & .RenderAttachment) {
        log_error("TypeGPU: the surface cannot be used as a render attachment");
        return .{}, false;
    }

    if caps.formatCount == 0 || caps.presentModeCount == 0 {
        log_error("TypeGPU: the surface lists no usable formats or present modes");
        return .{}, false;
    }

    format := select_surface_format(caps, options.format);

    if format == .Undefined {
        log_error("TypeGPU: the surface does not support the requested format %", options.format);
        return .{}, false;
    }

    state := New(Canvas_State);

    if !state {
        log_error("TypeGPU: could not allocate canvas context state");
        return .{}, false;
    }

    state.* = .{};
    state.window = options.window;
    state.surface = options.surface;
    state.adapter = options.adapter;
    state.device = root.device;
    state.format = format;
    state.present_mode = select_present_mode(caps);
    state.alpha_preference = options.alpha_mode;
    state.alpha_mode = selectAlphaMode(caps, state.alpha_preference);
    state.width, state.height = webgpu_window_size(options.window);

    record, reserved := root_reserve(root, .CANVAS, canvas_record_cleanup);

    if !reserved {
        free(state);
        return .{}, false;
    }

    root_publish(root, record, cast(*void) state);

    canvas.root = root;
    canvas.record = record;

    if state.width > 0 && state.height > 0 context_configure(*canvas);

    return canvas, true;
}

// The configured format reported by the context, or Undefined for a released handle.
contextFormat :: (canvas: *Canvas_Context) -> WGPUTextureFormat {
    state := contextState(canvas);
    if !state return .Undefined;
    return state.format;
}

contextWidth :: (canvas: *Canvas_Context) -> s32 {
    state := contextState(canvas);
    if !state return 0;
    return state.width;
}

contextHeight :: (canvas: *Canvas_Context) -> s32 {
    state := contextState(canvas);
    if !state return 0;
    return state.height;
}

contextPresentMode :: (canvas: *Canvas_Context) -> WGPUPresentMode {
    state := contextState(canvas);
    if !state return .Undefined;
    return state.present_mode;
}

contextAlphaMode :: (canvas: *Canvas_Context) -> WGPUCompositeAlphaMode {
    state := contextState(canvas);
    if !state return .Auto;
    return state.alpha_mode;
}

// Removes the context's configuration and frees its state by consuming the root record. The
// borrowed window, surface, adapter and device are left untouched. Repeated release is safe.
release :: (canvas: *Canvas_Context) {
    if !canvas.root return;

    root := canvas.root;

    if !root.closed root_consume(root, canvas.record, .CANVAS);

    canvas.root = null;
    canvas.record = -1;
}

// Reads the physical framebuffer size, reconfigures the surface when it changed and returns the
// dimensions to use for the next draw. Zero dimensions suspend drawing. After a lost surface,
// `check_format` re-queries the capabilities; if the configured format is gone, the context
// reports that the pipeline must be rebuilt for the new format instead of drawing with it.
contextRefreshSize :: (canvas: *Canvas_Context, root: *Root) -> width: s32, height: s32, status: Context_Size_Status {
    if !root_open(root) return 0, 0, .FAILED;

    if canvas.root != root {
        log_error("TypeGPU: contextRefreshSize with a context from another root");
        return 0, 0, .FAILED;
    }

    state := contextState(canvas);

    if !state || state.device != root.device {
        log_error("TypeGPU: contextRefreshSize without a live context");
        return 0, 0, .FAILED;
    }

    if state.needs_rebuild {
        log_error("TypeGPU: the canvas context now uses format %; rebuild the pipeline", state.format);
        return 0, 0, .REBUILD_REQUIRED;
    }

    width, height = webgpu_window_size(state.window);

    if width <= 0 || height <= 0 {
        state.width = width;
        state.height = height;
        return 0, 0, .SUSPENDED;
    }

    if state.check_format {
        state.check_format = false;

        caps: WGPUSurfaceCapabilities;

        if wgpuSurfaceGetCapabilities(state.surface, state.adapter, *caps) != .Success {
            log_error("TypeGPU: could not re-query the surface capabilities");
            return 0, 0, .FAILED;
        }

        defer wgpuSurfaceCapabilitiesFreeMembers(caps);

        state.alpha_mode = selectAlphaMode(caps, state.alpha_preference);
        state.needs_reconfigure = true;

        if !format_supported(caps, state.format) {
            next_format := select_surface_format(caps, .Undefined);

            if next_format == .Undefined {
                log_error("TypeGPU: the recovered surface lists no usable formats");
                return 0, 0, .FAILED;
            }

            state.format = next_format;
            state.width = width;
            state.height = height;
            state.needs_rebuild = true;

            return 0, 0, .REBUILD_REQUIRED;
        }
    }

    if !state.configured || state.needs_reconfigure || width != state.width || height != state.height {
        state.width = width;
        state.height = height;
        context_configure(canvas);
        state.needs_reconfigure = false;
    }

    return width, height, .READY;
}

// Marks the format-change rebuild as done. Call it after recreating the pipelines and any targets
// sized or formatted for `contextFormat`. The next ready frame reconfigures the surface with the
// new format.
contextRebuildComplete :: (canvas: *Canvas_Context) {
    state := contextState(canvas);
    if !state return;

    state.needs_rebuild = false;
    state.check_format = false;
    state.needs_reconfigure = true;
}

// Result of acquiring, recording and presenting one canvas frame.
Canvas_Draw_Status :: enum {
    DRAWN;
    SKIPPED;
    FAILED;
}

// Records one canvas frame. `submit` runs synchronously with the acquired drawable view and must
// submit its commands; the view expires when it returns. The caller keeps encoder ownership.
Canvas_Frame_Submitter :: #type (view: WGPUTextureView, userdata: *void) -> bool;

// Acquires the canvas once, hands the drawable view to `submit`, presents once and releases the
// frame. Skipped, reconfigure, failed and suboptimal outcomes match the previous draw path.
canvasDrawFrame :: (canvas: *Canvas_Context, submit: Canvas_Frame_Submitter, userdata: *void) -> Canvas_Draw_Status {
    canvas_state := contextState(canvas);

    if !canvas_state {
        log_error("TypeGPU: the canvas context has been released");
        return .FAILED;
    }

    if canvas_state.width <= 0 || canvas_state.height <= 0 || !canvas_state.configured {
        return .SKIPPED;
    }

    if canvas_state.needs_reconfigure {
        context_configure(canvas);
        canvas_state.needs_reconfigure = false;
    }

    frame: WGPUSurfaceTexture;
    wgpuSurfaceGetCurrentTexture(canvas_state.surface, *frame);

    action, suboptimal := acquisitionAction(frame.status, frame.texture != null);

    if action == .FAIL {
        if frame.texture wgpuTextureRelease(frame.texture);
        log_error("TypeGPU: surface acquisition failed with status %", frame.status);
        return .FAILED;
    }

    if action == .SKIP {
        if frame.texture wgpuTextureRelease(frame.texture);
        return .SKIPPED;
    }

    if action == .RECONFIGURE {
        if frame.texture wgpuTextureRelease(frame.texture);
        canvas_state.needs_reconfigure = true;
        if frame.status == .Lost canvas_state.check_format = true;
        return .SKIPPED;
    }

    view := wgpuTextureCreateView(frame.texture, null);

    if !view {
        wgpuTextureRelease(frame.texture);
        log_error("TypeGPU: could not create a view of the acquired surface texture");
        return .FAILED;
    }

    submitted := submit(view, userdata);
    presented: WGPUStatus = .Success;

    if submitted presented = wgpuSurfacePresent(canvas_state.surface);

    wgpuTextureViewRelease(view);
    wgpuTextureRelease(frame.texture);

    if !submitted {
        log_error("TypeGPU: could not submit the canvas frame");
        return .FAILED;
    }

    if presented != .Success {
        log_error("TypeGPU: presenting the canvas frame failed with status %", presented);
        return .FAILED;
    }

    if suboptimal canvas_state.needs_reconfigure = true;

    return .DRAWN;
}

#scope_module

// Resolves a context handle to root-owned state, validating the root and record first.
contextState :: (canvas: *Canvas_Context) -> *Canvas_State {
    if !canvas || !canvas.root return null;

    record := root_record(canvas.root, canvas.record, .CANVAS);

    if !record || !record.payload return null;

    return cast(*Canvas_State) record.payload;
}

// Configures the surface and makes this the one live configuration owner for it. An older context
// for the same surface is marked non-owning, so its release cannot unconfigure the newer one.
context_configure :: (canvas: *Canvas_Context) {
    state := contextState(canvas);
    if !state return;

    if state.width <= 0 || state.height <= 0 return;

    root := canvas.root;
    slot := root.last_slot;
    while slot >= 0 {
        record := *root.records[slot];
        slot = record.previous;

        if !record.live || record.kind != .CANVAS || !record.payload continue;

        other := cast(*Canvas_State) record.payload;

        if other != state && other.surface == state.surface {
            other.owns_configuration = false;
            other.configured = false;
            other.needs_reconfigure = true;
        }
    }

    config: WGPUSurfaceConfiguration;
    config.device = state.device;
    config.format = state.format;
    config.usage = .RenderAttachment;
    config.width = cast(u32) state.width;
    config.height = cast(u32) state.height;
    config.presentMode = state.present_mode;
    config.alphaMode = state.alpha_mode;

    wgpuSurfaceConfigure(state.surface, *config);

    state.configured = true;
    state.owns_configuration = true;
}

#scope_file

canvas_record_cleanup :: (record: *Resource_Record) {
    state := cast(*Canvas_State) record.payload;
    if !state return;

    if state.configured && state.owns_configuration && state.surface wgpuSurfaceUnconfigure(state.surface);

    free(state);
}
