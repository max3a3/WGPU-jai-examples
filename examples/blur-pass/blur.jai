// Shared separable-blur scene: image upload, ping-pong resources, typed groups, compute passes and
// full-screen presentation. The window and smoke entry points keep their own frame policy.

#import "Basic";
#import "Extensions/Assets";
#import "Extensions/Image";
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";
#load "oracle.jai";
#load "shaders.jai";

BLUR_ASSET_PATH :: "assets/blur/plums.jpg";
BLUR_FILTER_DIM :: 12;
BLUR_ITERATIONS :: 1;
BLUR_TILE_WIDTH :: 128;
BLUR_BAR_RGB :: s32.[13, 13, 13];

// The two settings the compute stage reads. WGSL puts i32 at 0 and u32 at 4, so the block is 8
// bytes with 4-byte alignment; the type-inferred uniform does not pad it to 16.
Blur_Settings :: struct {
    filter_dim: s32;
    block_dim: u32;
}

// The one client-declared I/O layout. Its members are the group 0 bindings.
Blur_IO_Resources :: struct {
    flip: tgpu.Typed_Uniform(u32);
    inTexture: tgpu.Texture;
    outTexture: tgpu.Texture;
}

// The stable compute resources. The pipeline captures what its composed source names.
Blur_Compute_Resources :: struct {
    settings: tgpu.Typed_Uniform(Blur_Settings);
    blur_sampler: tgpu.Sampler;
}

// The stable presentation resources, captured by the fragment stage.
Blur_Present_Resources :: struct {
    aspect: tgpu.Typed_Uniform(float32);
    blur_texture: tgpu.Texture;
    blur_sampler: tgpu.Sampler;
}

Blur_Scene :: struct {
    width: s32;
    height: s32;
    format: WGPUTextureFormat;
    filter_dim: u32;
    iterations: u32;
    source: tgpu.Texture;
    texture_a: tgpu.Texture;
    texture_b: tgpu.Texture;
    sampler: tgpu.Sampler;
    settings: tgpu.Typed_Uniform(Blur_Settings);
    flip_zero: tgpu.Typed_Uniform(u32);
    flip_one: tgpu.Typed_Uniform(u32);
    aspect: tgpu.Typed_Uniform(float32);
    io_layout: tgpu.Shared_Bind_Group_Layout;
    compute_groups: [3] tgpu.BindGroup;
    compute_pipeline: tgpu.Compute_Pipeline;
    render_pipeline: tgpu.Bound_Render_Pipeline;
    render_state: tgpu.Draw_State;
}

// Loads and decodes the canonical JPEG. On success the caller owns `image` and must deinit it.
load_blur_image :: (path: string) -> image: Image, success: bool {
    bytes, found := load_asset(path);

    if !found {
        log_error("blur pass: could not read the image asset '%'", path);
        return .{}, false;
    }

    defer array_free(bytes);

    decoded, ok, error := decode_image_as(bytes, .RGBA8);

    if !ok {
        log_error("blur pass: could not decode '%': %", path, error);
        return .{}, false;
    }

    expected := cast(u64) decoded.width * cast(u64) decoded.height * 4;

    if decoded.width <= 0 || decoded.height <= 0 || decoded.format != .RGBA8 ||
       cast(u64) decoded.pixels.count != expected {
        deinit(*decoded);
        log_error("blur pass: decoded '%' has an invalid RGBA8 size", path);
        return .{}, false;
    }

    return decoded, true;
}

// Creates every persistent blur resource and both pipelines. Smoke callers add CopySrc to A/B.
create_blur_scene :: (root: *tgpu.Root, format: WGPUTextureFormat, width, height: s32,
                      filter_dim: u32, iterations: u32, readback := false) -> scene: Blur_Scene, success: bool {
    if !root || root.closed {
        log_error("blur pass: create_blur_scene needs a live root");
        return .{}, false;
    }

    if width <= 0 || height <= 0 {
        log_error("blur pass: image dimensions must be positive, got % x %", width, height);
        return .{}, false;
    }

    if filter_dim == 0 || filter_dim > BLUR_TILE_WIDTH {
        log_error("blur pass: filter width must be in 1..%, got %", BLUR_TILE_WIDTH, filter_dim);
        return .{}, false;
    }

    if iterations == 0 {
        log_error("blur pass: iteration count must be positive");
        return .{}, false;
    }

    _, _, block_dim := blur_filter_extent(filter_dim);
    settings := Blur_Settings.{ filter_dim = cast(s32) filter_dim, block_dim = block_dim };

    scene.width = width;
    scene.height = height;
    scene.format = format;
    scene.filter_dim = filter_dim;
    scene.iterations = iterations;

    scene.source, success = tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = .RGBA8Unorm,
        usage = .TextureBinding | .CopyDst,
        label = "blur source",
    });

    if !success return .{}, false;

    target_usage := WGPUTextureUsage.TextureBinding | .StorageBinding;
    if readback target_usage |= .CopySrc;

    scene.texture_a, success = tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = .RGBA8Unorm,
        usage = target_usage,
        label = "blur ping pong A",
    });

    if !success return .{}, false;

    scene.texture_b, success = tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = .RGBA8Unorm,
        usage = target_usage,
        label = "blur ping pong B",
    });

    if !success return .{}, false;

    scene.sampler, success = tgpu.createSampler(root, .{
        mag_filter = .Linear,
        min_filter = .Linear,
    });

    if !success return .{}, false;

    scene.settings, success = tgpu.createUniform(root, Blur_Settings, settings);

    if !success return .{}, false;

    scene.flip_zero, success = tgpu.createUniform(root, u32, 0);

    if !success return .{}, false;

    scene.flip_one, success = tgpu.createUniform(root, u32, 1);

    if !success return .{}, false;

    scene.aspect, success = tgpu.createUniform(root, float32, 1.0);

    if !success return .{}, false;

    scene.io_layout, success = tgpu.bindGroupLayout(root, tgpu.Uniform_Binding.[
        tgpu.uniformBinding("flip", u32, .Compute),
        tgpu.texture2DBinding("inTexture", .Compute),
        tgpu.storageTexture2DBinding("outTexture", .Compute),
    ]);

    if !success return .{}, false;

    if !create_blur_groups(root, *scene) return .{}, false;
    if !create_blur_pipelines(root, *scene) return .{}, false;

    return scene, true;
}

#scope_file

create_blur_groups :: (root: *tgpu.Root, scene: *Blur_Scene) -> bool {
    success: bool;

    scene.compute_groups[0], success = tgpu.createBindGroup(root, scene.io_layout,
        Blur_IO_Resources.{ flip = scene.flip_zero, inTexture = scene.source, outTexture = scene.texture_a });
    if !success return false;
    scene.compute_groups[1], success = tgpu.createBindGroup(root, scene.io_layout,
        Blur_IO_Resources.{ flip = scene.flip_one, inTexture = scene.texture_a, outTexture = scene.texture_b });
    if !success return false;
    scene.compute_groups[2], success = tgpu.createBindGroup(root, scene.io_layout,
        Blur_IO_Resources.{ flip = scene.flip_zero, inTexture = scene.texture_b, outTexture = scene.texture_a });
    return success;
}

create_blur_pipelines :: (root: *tgpu.Root, scene: *Blur_Scene) -> bool {
    compute_resources := Blur_Compute_Resources.{
        settings = scene.settings,
        blur_sampler = scene.sampler,
    };

    success: bool;
    scene.compute_pipeline, success = tgpu.createComputePipeline(root, BLUR_COMPUTE_WGSL,
                                                                  *scene.io_layout, *compute_resources);
    if !success return false;

    return create_blur_render_pipeline(root, scene);
}

#scope_module

create_blur_render_pipeline :: (root: *tgpu.Root, scene: *Blur_Scene) -> bool {
    present := Blur_Present_Resources.{
        aspect = scene.aspect,
        blur_texture = scene.texture_b,
        blur_sampler = scene.sampler,
    };

    success: bool;
    scene.render_pipeline, success = tgpu.createRenderPipeline(root, .{
        vertex = tgpu.fullScreenTriangle(),
        fragment = tgpu.fragmentFn(BLUR_FRAGMENT_WGSL, "main", *present),
        targets = .{ format = scene.format },
    });

    if !success return false;

    return use_blur_pipeline(scene, scene.render_pipeline);
}

use_blur_pipeline :: (scene: *Blur_Scene, pipeline: tgpu.Bound_Render_Pipeline) -> bool {
    if !pipeline.pipeline {
        log_error("blur pass: could not prepare the presentation draw state");
        return false;
    }

    scene.render_state = .{ pipeline = pipeline };
    scene.render_pipeline = pipeline;
    return true;
}

upload_blur_image :: (scene: *Blur_Scene, image: Image) -> bool {
    if image.width != scene.width || image.height != scene.height {
        log_error("blur pass: image is % x %, but the scene is % x %",
                  image.width, image.height, scene.width, scene.height);
        return false;
    }

    return tgpu.write(scene.source, image.pixels);
}

// Updates the contain-fit aspect. The blur result itself is independent of canvas size.
write_blur_aspect :: (scene: *Blur_Scene, canvas_width, canvas_height: s32) -> bool {
    if canvas_width <= 0 || canvas_height <= 0 return false;

    canvas_aspect := cast(float32) canvas_width / cast(float32) canvas_height;
    image_aspect := cast(float32) scene.width / cast(float32) scene.height;
    return tgpu.write(scene.aspect, canvas_aspect / image_aspect);
}

blur_ceil_div :: (value: s32, divisor: u32) -> u32 {
    return cast(u32) ((cast(u64) value + divisor - 1) / divisor);
}

// Records source -> A -> B, then B -> A -> B for each additional iteration, on one encoder.
run_blur :: (scene: *Blur_Scene) -> bool {
    _, _, block_dim := blur_filter_extent(scene.filter_dim);
    horizontal_x := blur_ceil_div(scene.width, block_dim);
    horizontal_y := blur_ceil_div(scene.height, 4);
    vertical_x := blur_ceil_div(scene.height, block_dim);
    vertical_y := blur_ceil_div(scene.width, 4);

    dispatches: [..] tgpu.Compute_Dispatch;
    defer array_free(dispatches);

    first, ok := tgpu.prepareComputeDispatch(scene.compute_pipeline, scene.compute_groups[0],
                                             horizontal_x, horizontal_y);
    if !ok return false;
    array_add(*dispatches, first);

    second, second_ok := tgpu.prepareComputeDispatch(scene.compute_pipeline, scene.compute_groups[1],
                                                      vertical_x, vertical_y);
    if !second_ok return false;
    array_add(*dispatches, second);

    for iteration: 1..scene.iterations - 1 {
        third, third_ok := tgpu.prepareComputeDispatch(scene.compute_pipeline, scene.compute_groups[2],
                                                       horizontal_x, horizontal_y);
        if !third_ok return false;
        array_add(*dispatches, third);

        fourth, fourth_ok := tgpu.prepareComputeDispatch(scene.compute_pipeline, scene.compute_groups[1],
                                                         vertical_x, vertical_y);
        if !fourth_ok return false;
        array_add(*dispatches, fourth);
    }

    return tgpu.dispatchMany(dispatches);
}

// Presents B into a borrowed offscreen view or the canvas with the module's attachment defaults.
draw_blur :: (scene: *Blur_Scene, color_view: WGPUTextureView = null,
              canvas: *tgpu.Canvas_Context = null) -> tgpu.Draw_Outcome {
    attachment: tgpu.Color_Attachment;
    if canvas attachment.context = canvas;
    else if color_view attachment.view = color_view;
    else {
        log_error("blur pass: a draw needs a colour view or a canvas context");
        return .Failed;
    }

    target := tgpu.withColorAttachment(scene.render_state, attachment);
    if !target.state.pipeline.pipeline {
        log_error("blur pass: could not prepare the colour attachment");
        return .Failed;
    }

    return tgpu.draw(target, 3);
}
