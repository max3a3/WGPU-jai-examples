// Headless fixture upload, packed-row readback and offscreen presentation for Game of Life.

gol_smoke_live_count :: (root: *tgpu.Root) -> s64 {
    #if tgpu.LEDGER_DEBUG {
        return tgpu.rootLiveCount(root);
    } else {
        return -1;
    }
}

// A brush stroke record for a fixture segment.
gol_smoke_stroke :: (start_x, start_y, end_x, end_y, radius: float32, mode: u32) -> GOL_Brush_Stroke {
    return .{
        start = float32.[start_x, start_y],
        end = float32.[end_x, end_y],
        radius = radius,
        mode = mode,
    };
}

gol_smoke_upload_words :: (root: *tgpu.Root, scene: *GOL_Scene, index: s32, words: [] u32) -> bool {
    expected := cast(s64) (scene.packed_width * scene.game_size);
    if index < 0 || index > 1 || words.count != expected return false;

    destination: WGPUTexelCopyTextureInfo;
    destination.texture = scene.textures[index].native_texture;
    destination.aspect = .All;
    layout: WGPUTexelCopyBufferLayout;
    layout.bytesPerRow = cast(u32) (scene.packed_width * 4);
    layout.rowsPerImage = scene.game_size;
    size := WGPUExtent3D.{
        width = scene.packed_width,
        height = scene.game_size,
        depthOrArrayLayers = 1,
    };
    wgpuQueueWriteTexture(root.queue, *destination, words.data, cast(u64) (words.count * 4), *layout, *size);
    return true;
}

// The stdlib readback rounds each copy row to 256 bytes and strips that padding. At the default
// width the packed row is 128 bytes; the returned payload is exactly one u32 per packed texel.
gol_smoke_read_words :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                         scene: *GOL_Scene, index: s32) -> [] u32 {
    if index < 0 || index > 1 return .[];
    bytes := webgpu_read_texture(instance, device, root.queue, scene.textures[index].native_texture,
                                 cast(s32) scene.packed_width, cast(s32) scene.game_size, 4);
    expected := cast(s64) (scene.packed_width * scene.game_size * 4);
    if bytes.count != expected {
        array_free(bytes);
        return .[];
    }

    words: [] u32;
    array_resize(*words, expected / 4, initialize = false);
    memcpy(words.data, bytes.data, expected);
    array_free(bytes);
    return words;
}

gol_smoke_render :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, scene: *GOL_Scene,
                     width, height: s32) -> [] u8 {
    target, created := tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = scene.format,
        usage = .RenderAttachment | .CopySrc,
        label = "game-of-life smoke target",
    });
    if !created return .[];
    defer tgpu.release(*target);

    if gol_draw(scene, .{ view = target.native_view, format = scene.format }, width, height) != .Drawn return .[];
    return webgpu_read_texture(instance, device, root.queue, target.native_texture, width, height);
}

gol_smoke_pixel :: (pixels: []u8, width, x, y: s32) -> *u8 {
    return pixels.data + (cast(s64) y * width + x) * 4;
}
