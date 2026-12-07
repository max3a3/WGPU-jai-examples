// Renderer ownership: device/queue are borrowed, while the depth attachment, surface configuration,
// engine layouts/cache/per-draw buffer/engine groups and pipeline registry are renderer-owned. The
// scene frame in `renderer_scene.jai` presents exactly once. A device invalidation bumps the context
// generation and stops draws; a surface recovery only reconfigures and keeps drawing.

Render_Status :: enum {
    DRAWN;
    SUSPENDED;
    REBUILD_REQUIRED;
    DEVICE_LOST;
    FAILED;
}

Renderer_Options :: struct {
    device: WGPUDevice;
    queue: WGPUQueue;
    surface: Surface_Options;
    format: WGPUTextureFormat = .Undefined;
    depth := true;
    clear_color: WGPUColor = .{ r = 0, g = 0, b = 0, a = 1 };
    per_draw_size: u64 = DEFAULT_PER_DRAW_SIZE;
}

Renderer :: struct {
    gpu: GPU_Context;
    surface: Surface_Target;
    has_surface: bool;
    depth_enabled: bool;
    depth_format: WGPUTextureFormat;
    depth_texture: WGPUTexture;
    depth_view: WGPUTextureView;
    depth_width: s32;
    depth_height: s32;
    clear_color: WGPUColor;
    device_lost: bool;
    engine_layouts: Engine_Layouts;
    layout_cache: Layout_Cache;
    per_draw: Per_Draw_Buffer;
    engine_groups: Engine_Bind_Groups;
    pipelines: Pipeline_Registry;
    queue: [..] *Mesh;
    prepared: [..] Prepared_Draw;
    time: float;
    delta_time: float;
    passes: u64;
    submits: u64;
    presents: u64;
    draws: u64;
    indexed_draws: u64;
    vertex_draws: u64;
    indirect_draws: u64;
    pipeline_sets: u64;
    bind_group_sets: u64;
    vertex_buffer_sets: u64;
    index_buffer_sets: u64;
    alive: bool;
}

// Initializes a renderer over a borrowed device. With a surface, the presentation format is
// selected from its capabilities; without one, `format` names the offscreen target format.
// A failed partial initialization releases everything it acquired.
init_renderer :: (renderer: *Renderer, options: Renderer_Options) -> bool {
    if !renderer return false;

    if renderer.alive {
        log_error("OGPU: init_renderer on a live renderer");
        return false;
    }

    renderer.* = .{};

    if !init_gpu_context(*renderer.gpu, options.device, options.queue) return false;

    renderer.alive = true;
    renderer.depth_enabled = options.depth;
    renderer.clear_color = options.clear_color;
    renderer.depth_format = .Depth24Plus;
    renderer.has_surface = options.surface.surface != null;

    if renderer.has_surface {
        if !init_surface(*renderer.surface, *renderer.gpu, options.surface) {
            destroy_renderer(renderer);
            return false;
        }
    } else {
        if options.format == .Undefined {
            log_error("OGPU: an offscreen renderer needs a colour format");
            destroy_renderer(renderer);
            return false;
        }

        renderer.gpu.format = options.format;
    }

    if !renderer_init_scene_resources(renderer, options.per_draw_size) {
        destroy_renderer(renderer);
        return false;
    }

    return true;
}

// Releases the depth attachment and the surface configuration. The borrowed device, queue, window,
// adapter and surface remain application-owned. Repeated destruction is safe.
destroy_renderer :: (renderer: *Renderer) {
    if !renderer return;

    destroy_pipeline_registry(*renderer.pipelines);
    destroy_engine_bind_groups(*renderer.engine_groups);
    destroy_per_draw_buffer(*renderer.per_draw);
    destroy_layout_cache(*renderer.layout_cache);
    destroy_engine_layouts(*renderer.engine_layouts);
    array_free(renderer.queue);
    array_free(renderer.prepared);

    renderer_release_depth(renderer);

    if renderer.has_surface destroy_surface(*renderer.surface);

    renderer.* = .{};
}

// The engine's layouts, layout cache, per-draw buffer, engine groups and pipeline registry. All are
// renderer-owned and released by `destroy_renderer`.
renderer_init_scene_resources :: (renderer: *Renderer, per_draw_size: u64) -> bool {
    if !init_engine_layouts(*renderer.engine_layouts, *renderer.gpu) return false;

    if !init_layout_cache(*renderer.layout_cache, *renderer.gpu) return false;

    if !init_per_draw_buffer(*renderer.per_draw, *renderer.gpu, .{ size = per_draw_size }) return false;

    if !update_engine_bind_groups(*renderer.engine_groups, *renderer.engine_layouts, *renderer.per_draw) return false;

    return init_pipeline_registry(*renderer.pipelines, renderer.gpu.device);
}

// The time block read by group 3. Call once per frame before rendering.
renderer_set_time :: (renderer: *Renderer, seconds, delta: float) {
    renderer.time = seconds;
    renderer.delta_time = delta;
}

// Clears an offscreen target once and submits without presenting.
renderer_clear_target :: (renderer: *Renderer, target: *Offscreen_Target) -> Render_Status {
    if renderer.device_lost return .DEVICE_LOST;
    if !renderer.alive || !gpu_context_live(*renderer.gpu) return .FAILED;
    if !target || !target.view return .FAILED;

    if target.width <= 0 || target.height <= 0 {
        renderer.gpu.width = target.width;
        renderer.gpu.height = target.height;
        return .SUSPENDED;
    }

    if !renderer_ensure_depth(renderer, target.width, target.height) return .FAILED;

    renderer.gpu.width = target.width;
    renderer.gpu.height = target.height;
    renderer.gpu.format = target.format;

    if !renderer_clear(renderer, target.view, target.width, target.height) return .FAILED;

    return .DRAWN;
}

// Refresh before client projection preparation; frame rechecks without polling more native events.
renderer_refresh :: (renderer: *Renderer) -> Render_Status {
    if renderer.device_lost return .DEVICE_LOST;
    if !renderer.alive || !gpu_context_live(*renderer.gpu) || !renderer.has_surface return .FAILED;
    width, height, status := surface_refresh_size(*renderer.surface, *renderer.gpu);
    if status == .SUSPENDED return .SUSPENDED;
    if status == .REBUILD_REQUIRED return .REBUILD_REQUIRED;
    if status == .FAILED return .FAILED;
    if !renderer_ensure_depth(renderer, width, height) return .FAILED;
    return .DRAWN;
}

// Recreates the depth attachment for a new target size. Surface frames resize through refresh;
// this is the explicit path for offscreen and manual targets.
renderer_resize :: (renderer: *Renderer, width, height: s32) -> bool {
    if !renderer.alive return false;

    renderer.gpu.width = width;
    renderer.gpu.height = height;

    if width <= 0 || height <= 0 return false;

    return renderer_ensure_depth(renderer, width, height);
}

// Records the application's device-loss report. No further frame draws until the owner rebuilds.
renderer_report_device_lost :: (renderer: *Renderer) {
    if !renderer.alive || renderer.device_lost return;

    renderer.device_lost = true;
    renderer.gpu.generation += 1;
    renderer_release_depth(renderer);
}

// Records a lost/outdated surface. The next frame re-queries capabilities and reconfigures; draws
// resume without a new generation.
renderer_report_surface_lost :: (renderer: *Renderer) {
    if !renderer.alive || !renderer.has_surface return;

    surface_lost(*renderer.surface);
}

// Acknowledges a surface format rebuild; the next frame reconfigures and draws.
renderer_surface_rebuild_complete :: (renderer: *Renderer) {
    if !renderer.alive || !renderer.has_surface return;

    surface_rebuild_complete(*renderer.surface);
}

renderer_set_clear_color :: (renderer: *Renderer, color: WGPUColor) {
    renderer.clear_color = color;
}

renderer_generation :: (renderer: *Renderer) -> u64 {
    return renderer.gpu.generation;
}

renderer_width :: (renderer: *Renderer) -> s32 {
    return renderer.gpu.width;
}

renderer_height :: (renderer: *Renderer) -> s32 {
    return renderer.gpu.height;
}

renderer_format :: (renderer: *Renderer) -> WGPUTextureFormat {
    return renderer.gpu.format;
}

#scope_module

// Recreates the depth texture when the requested target size changed. Returns true when depth is
// disabled, so callers need no branch.
renderer_ensure_depth :: (renderer: *Renderer, width, height: s32) -> bool {
    if !renderer.depth_enabled return true;
    if renderer.depth_view && renderer.depth_width == width && renderer.depth_height == height return true;

    renderer_release_depth(renderer);

    desc: WGPUTextureDescriptor;
    desc.label = to_string_view("ogpu depth");
    desc.usage = WGPUTextureUsage.RenderAttachment;
    desc.dimension = ._2D;
    desc.size = .{ width = cast(u32) width, height = cast(u32) height, depthOrArrayLayers = 1 };
    desc.format = renderer.depth_format;
    desc.mipLevelCount = 1;
    desc.sampleCount = 1;

    texture := wgpuDeviceCreateTexture(renderer.gpu.device, *desc);

    if !texture {
        log_error("OGPU: the device could not create a % x % depth texture", width, height);
        return false;
    }

    view := wgpuTextureCreateView(texture, null);

    if !view {
        wgpuTextureRelease(texture);
        log_error("OGPU: could not create the depth view");
        return false;
    }

    renderer.depth_texture = texture;
    renderer.depth_view = view;
    renderer.depth_width = width;
    renderer.depth_height = height;

    return true;
}

renderer_release_depth :: (renderer: *Renderer) {
    if renderer.depth_view wgpuTextureViewRelease(renderer.depth_view);
    if renderer.depth_texture wgpuTextureRelease(renderer.depth_texture);

    renderer.depth_view = null;
    renderer.depth_texture = null;
    renderer.depth_width = 0;
    renderer.depth_height = 0;
}

// Encodes one clear pass into a fresh encoder and submits it. No presentation.
renderer_clear :: (renderer: *Renderer, view: WGPUTextureView, width, height: s32) -> bool {
    encoder := wgpuDeviceCreateCommandEncoder(renderer.gpu.device, null);

    if !encoder {
        log_error("OGPU: could not create the clear encoder");
        return false;
    }

    defer wgpuCommandEncoderRelease(encoder);

    color: WGPURenderPassColorAttachment;
    color.view = view;
    color.loadOp = .Clear;
    color.storeOp = .Store;
    color.clearValue = renderer.clear_color;

    pass_desc: WGPURenderPassDescriptor;
    pass_desc.colorAttachmentCount = 1;
    pass_desc.colorAttachments = *color;

    depth_desc: WGPURenderPassDepthStencilAttachment;

    if renderer.depth_view {
        depth_desc.view = renderer.depth_view;
        depth_desc.depthLoadOp = .Clear;
        depth_desc.depthStoreOp = .Store;
        depth_desc.depthClearValue = 1.0;
        pass_desc.depthStencilAttachment = *depth_desc;
    }

    pass := wgpuCommandEncoderBeginRenderPass(encoder, *pass_desc);

    if !pass {
        log_error("OGPU: could not begin the clear pass");
        return false;
    }

    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    commands := wgpuCommandEncoderFinish(encoder, null);

    if !commands {
        log_error("OGPU: could not finish the clear encoder");
        return false;
    }

    defer wgpuCommandBufferRelease(commands);

    wgpuQueueSubmit(renderer.gpu.queue, 1, *commands);

    renderer.submits += 1;

    return true;
}
