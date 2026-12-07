// Bitpacked Game of Life scene: persistent textures, named layouts, one scene uniform record whose
// referenced members the module captures per stage, immediate dispatches and the integer-load
// display path from the standalone TypeScript example.

#import "Basic";
#import "Math";
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";

#load "shaders.jai";

GOL_GAME_SIZE :: 1024;
GOL_CELLS_PER_TEXEL :: 32;
GOL_PACKED_WIDTH :: GOL_GAME_SIZE / GOL_CELLS_PER_TEXEL;
GOL_TILE_SIZE :: 16;
GOL_BRUSH_WORKGROUP :: 8;
GOL_BRUSH_RADIUS :: 0.02;
GOL_BRUSH_MODE :: 2;
GOL_STEPS_PER_FRAME :: 1;
GOL_MAX_SEED :: 100_000;

GOL_Zoom_Data :: struct {
    enabled: u32;
    level: float32;
    centerX: float32;
    centerY: float32;
}

GOL_Brush_Stroke :: struct {
    start: [2] float32;
    end: [2] float32;
    radius: float32;
    mode: u32;
}

// The four uniforms the shader stages read. A stage descriptor borrows this record; the module
// captures only the members its composed source names, in this declaration order.
GOL_Uniforms :: struct {
    game_size: tgpu.Typed_Uniform(u32);
    seed: tgpu.Typed_Uniform(u32);
    zoom: tgpu.Typed_Uniform(GOL_Zoom_Data);
    stroke: tgpu.Typed_Uniform(GOL_Brush_Stroke);
}

// One record per shared layout. Its member names are the layout keys; each member's type is the
// role the layout declares, so a texture slot can be sampled or stored by the same type.
GOL_Compute_Resources :: struct {
    current: tgpu.Texture;
    next: tgpu.Texture;
    sampler: tgpu.Sampler;
}

GOL_Display_Resources :: struct {
    source: tgpu.Texture;
}

GOL_Scene :: struct {
    game_size: u32;
    packed_width: u32;
    format: WGPUTextureFormat;
    textures: [2] tgpu.Texture;
    sampler: tgpu.Sampler;
    uniforms: GOL_Uniforms;
    compute_layout: tgpu.Shared_Bind_Group_Layout;
    display_layout: tgpu.Shared_Bind_Group_Layout;
    compute_groups: [2] tgpu.BindGroup;
    display_groups: [2] tgpu.BindGroup;
    init_pipeline: tgpu.Compute_Pipeline;
    step_pipeline: tgpu.Compute_Pipeline;
    paint_pipeline: tgpu.Compute_Pipeline;
    display_pipeline: tgpu.Bound_Render_Pipeline;
    // Workgroup counts: 8 x 8 for init and paint, 16 x 16 for step.
    brush_groups_x, brush_groups_y: u32;
    tile_groups_x, tile_groups_y: u32;
    even: s32;
}

// Creates every persistent resource once. Fixture textures alone add copy usage; the interactive
// path has no uploads, staging resources, vertex buffers or per-frame pipeline/group creation.
create_game_of_life_scene :: (root: *tgpu.Root, format: WGPUTextureFormat, game_size: u32 = GOL_GAME_SIZE,
                              seed: u32 = 0, fixture := false, initialize := true) -> scene: GOL_Scene, success: bool {
    if game_size == 0 || game_size % GOL_CELLS_PER_TEXEL != 0 {
        log_error("game-of-life: logical width % must be a positive multiple of 32", game_size);
        return .{}, false;
    }
    if !gol_device_limits_supported(root.device, game_size) return .{}, false;

    scene.game_size = game_size;
    scene.packed_width = game_size / GOL_CELLS_PER_TEXEL;
    scene.format = format;

    texture_usage := WGPUTextureUsage.TextureBinding | .StorageBinding;
    if fixture texture_usage |= .CopySrc | .CopyDst;

    for index: 0..1 {
        scene.textures[index], success = tgpu.createTexture(root, .{
            width = cast(s32) scene.packed_width,
            height = cast(s32) game_size,
            format = .R32Uint,
            usage = texture_usage,
            label = ifx index == 0 then "game-of-life state A" else "game-of-life state B",
        });
        if !success return .{}, false;
    }

    scene.sampler, success = tgpu.createSampler(root, .{
        address_u = .Repeat,
        address_v = .Repeat,
    });
    if !success return .{}, false;

    scene.uniforms.game_size, success = tgpu.createUniform(root, u32, game_size);
    if !success return .{}, false;
    scene.uniforms.seed, success = tgpu.createUniform(root, u32, seed);
    if !success return .{}, false;
    scene.uniforms.zoom, success = tgpu.createUniform(root, GOL_Zoom_Data,
        .{ enabled = 0, level = 1, centerX = 0.5, centerY = 0.5 }, "ZoomParams");
    if !success return .{}, false;
    scene.uniforms.stroke, success = tgpu.createUniform(root, GOL_Brush_Stroke,
        .{ start = float32.[0.5, 0.5], end = float32.[0.5, 0.5], radius = GOL_BRUSH_RADIUS, mode = GOL_BRUSH_MODE },
        "BrushStroke");
    if !success return .{}, false;

    scene.compute_layout, success = tgpu.bindGroupLayout(root, tgpu.Uniform_Binding.[
        tgpu.texture2DBinding("current", .Uint, .R32Uint, .Compute),
        tgpu.storageTexture2DBinding("next", .R32Uint, .WriteOnly, .Compute),
        tgpu.nonFilteringSamplerBinding("sampler", .Compute),
    ]);
    if !success return .{}, false;

    scene.display_layout, success = tgpu.bindGroupLayout(root, tgpu.Uniform_Binding.[
        tgpu.storageTexture2DBinding("source", .R32Uint, .ReadOnly, .Fragment),
    ]);
    if !success return .{}, false;

    for index: 0..1 {
        other := 1 - index;
        compute_resources := GOL_Compute_Resources.{
            current = scene.textures[index],
            next = scene.textures[other],
            sampler = scene.sampler,
        };
        scene.compute_groups[index], success = tgpu.createBindGroup(root, scene.compute_layout,
                                                                    compute_resources);
        if !success return .{}, false;

        display_resources := GOL_Display_Resources.{ source = scene.textures[index] };
        scene.display_groups[index], success = tgpu.createBindGroup(root, scene.display_layout,
                                                                    display_resources);
        if !success return .{}, false;
    }

    if !gol_create_compute_pipelines(root, *scene) return .{}, false;
    if !gol_create_display_pipeline(root, *scene, format) return .{}, false;

    scene.brush_groups_x = gol_workgroups(scene.packed_width, GOL_BRUSH_WORKGROUP);
    scene.brush_groups_y = gol_workgroups(game_size, GOL_BRUSH_WORKGROUP);
    scene.tile_groups_x = gol_workgroups(scene.packed_width, GOL_TILE_SIZE);
    scene.tile_groups_y = gol_workgroups(game_size, GOL_TILE_SIZE);

    if initialize && !gol_dispatch_init(*scene) return .{}, false;
    return scene, true;
}

// Dispatches init with the seed already in the uniform. Startup uses the initial uniform write;
// reseeding writes the seed first.
gol_dispatch_init :: (scene: *GOL_Scene) -> bool {
    return tgpu.dispatchWorkgroups(scene.init_pipeline, scene.compute_groups[0],
                                   scene.brush_groups_x, scene.brush_groups_y);
}

// Seeds the board through the init pipeline. The seed write precedes the dispatch, so the kernel
// observes it; the init pairing writes texel state B without moving the parity.
gol_seed_board :: (scene: *GOL_Scene, seed: u32) -> bool {
    if !tgpu.write(scene.uniforms.seed, seed) return false;

    return gol_dispatch_init(scene);
}

// Paint reads the displayed texture and writes the other one. Parity is published only after submit.
gol_paint :: (scene: *GOL_Scene, stroke: GOL_Brush_Stroke) -> bool {
    if !tgpu.write(scene.uniforms.stroke, stroke) return false;

    next_even := 1 - scene.even;
    if !tgpu.dispatchWorkgroups(scene.paint_pipeline, scene.compute_groups[next_even],
                                scene.brush_groups_x, scene.brush_groups_y) return false;
    scene.even = next_even;
    return true;
}

// The step seed is written after paint submission, so random paint observes the preceding seed.
gol_step_seed :: (scene: *GOL_Scene, seed: u32) -> bool {
    if !tgpu.write(scene.uniforms.seed, seed) return false;

    next_even := 1 - scene.even;
    if !tgpu.dispatchWorkgroups(scene.step_pipeline, scene.compute_groups[next_even],
                                scene.tile_groups_x, scene.tile_groups_y) return false;
    scene.even = next_even;
    return true;
}

gol_step :: (scene: *GOL_Scene, timestamp_ms: u32) -> bool {
    return gol_step_seed(scene, timestamp_ms % GOL_MAX_SEED);
}

// Draws display group 1-even into the centered square viewport; the rest of the target stays cleared.
gol_draw :: (scene: *GOL_Scene, attachment: tgpu.Color_Attachment, width, height: s32) -> tgpu.Draw_Outcome {
    state := tgpu.withPipelineGroup(scene.display_pipeline, scene.display_groups[1 - scene.even]);
    side := cast(float32) min(width, height);
    state = tgpu.withCenteredViewport(state, cast(float32) width, cast(float32) height, side, side);
    color := attachment;
    color.clear_value = .{ 0, 0, 0, 1 };
    target := tgpu.withColorAttachment(state, color);
    if target.state.pipeline.pipeline == null return .Failed;
    return tgpu.draw(target, 3);
}

// Surface-format recovery rebuilds only this pipeline; textures, groups, uniforms and parity survive.
gol_rebuild_display_pipeline :: (root: *tgpu.Root, scene: *GOL_Scene, format: WGPUTextureFormat) -> bool {
    tgpu.release(*scene.display_pipeline);
    if !gol_create_display_pipeline(root, scene, format) return false;
    scene.format = format;
    return true;
}

#scope_file

// Each stage names the uniform members its composed source reads; the module captures exactly those.
gol_create_compute_pipelines :: (root: *tgpu.Root, scene: *GOL_Scene) -> bool {
    scene.init_pipeline, _ = tgpu.createComputePipeline(root, GOL_INIT_SOURCE, *scene.compute_layout,
                                                        *scene.uniforms, "randomInit");
    if scene.init_pipeline.pipeline == null return false;

    scene.step_pipeline, _ = tgpu.createComputePipeline(root, GOL_STEP_SOURCE, *scene.compute_layout,
                                                        *scene.uniforms, "bitpackedStep");
    if scene.step_pipeline.pipeline == null return false;

    scene.paint_pipeline, _ = tgpu.createComputePipeline(root, GOL_PAINT_SOURCE, *scene.compute_layout,
                                                         *scene.uniforms, "paintStroke");
    return scene.paint_pipeline.pipeline != null;
}

gol_create_display_pipeline :: (root: *tgpu.Root, scene: *GOL_Scene, format: WGPUTextureFormat) -> bool {
    scene.display_pipeline, _ = tgpu.createRenderPipeline(root, .{
        vertex = tgpu.fullScreenTriangle(),
        fragment = tgpu.fragmentFn(GOL_DISPLAY_SOURCE, "main", *scene.uniforms),
        targets = .{ format = format },
        shared_layout = *scene.display_layout,
    });
    return scene.display_pipeline.pipeline != null;
}

gol_workgroups :: (count, edge: u32) -> u32 {
    return (count + edge - 1) / edge;
}

gol_device_limits_supported :: (device: WGPUDevice, game_size: u32) -> bool {
    limits: WGPULimits;
    if wgpuDeviceGetLimits(device, *limits) != .Success {
        log_error("game-of-life: could not query device limits");
        return false;
    }
    if game_size > limits.maxTextureDimension2D || scene_packed_width(game_size) > limits.maxTextureDimension2D {
        log_error("game-of-life: % cells exceed the device texture limit", game_size);
        return false;
    }
    if limits.maxComputeWorkgroupSizeX < GOL_TILE_SIZE || limits.maxComputeWorkgroupSizeY < GOL_TILE_SIZE ||
       limits.maxComputeInvocationsPerWorkgroup < GOL_TILE_SIZE * GOL_TILE_SIZE {
        log_error("game-of-life: the device cannot run a % x % workgroup", GOL_TILE_SIZE, GOL_TILE_SIZE);
        return false;
    }
    if gol_workgroups(scene_packed_width(game_size), GOL_TILE_SIZE) > limits.maxComputeWorkgroupsPerDimension ||
       gol_workgroups(game_size, GOL_TILE_SIZE) > limits.maxComputeWorkgroupsPerDimension {
        log_error("game-of-life: the dispatch exceeds the device workgroup limit");
        return false;
    }
    return true;
}

scene_packed_width :: (game_size: u32) -> u32 {
    return game_size / GOL_CELLS_PER_TEXEL;
}
