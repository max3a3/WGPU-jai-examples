// Tightly packed RGBA8 uploads for a live root-owned texture.

// Uploads `pixels` through the texture's own root. Fails on a released texture handle.
write :: (texture: Texture, pixels: [] u8) -> bool {
    if !texture.root {
        log_error("TypeGPU: write to a released texture");
        return false;
    }

    return writeTexture(texture.root, texture, pixels);
}

// Uploads the whole base level of a single-layer, single-sample `RGBA8Unorm` texture. Rows are
// tightly packed and top-to-bottom; queue writes accept this layout without readback padding.
writeTexture :: (root: *Root, texture: Texture, pixels: [] u8) -> bool {
    if texture.sample_count != 1 {
        log_error("TypeGPU: writeTexture needs a single-sample texture");
        return false;
    }

    if texture.layers != 1 {
        log_error("TypeGPU: writeTexture needs a single-layer texture, got % layers",
                  texture.layers);
        return false;
    }

    return writeTextureLayer(root, texture, pixels, 0);
}

// Uploads one tightly packed face into a single sample `RGBA8Unorm` texture layer at mip 0. The
// texture may be layered; the layer must exist. Rows are top-to-bottom with no padding.
writeTextureLayer :: (root: *Root, texture: Texture, pixels: [] u8, layer: u32) -> bool {
    if !root_open(root) return false;

    if texture.root != root {
        log_error("TypeGPU: writeTexture on a texture from a different root");
        return false;
    }

    record := root_record(root, texture.record, .TEXTURE);

    if !record || !record.payload {
        log_error("TypeGPU: writeTexture on a released texture");
        return false;
    }

    if texture.width <= 0 || texture.height <= 0 {
        log_error("TypeGPU: writeTexture needs positive dimensions, got % x %", texture.width, texture.height);
        return false;
    }

    if texture.format != .RGBA8Unorm {
        log_error("TypeGPU: writeTexture needs an RGBA8Unorm texture, got %", texture.format);
        return false;
    }

    if texture.sample_count != 1 {
        log_error("TypeGPU: writeTexture needs a single-sample texture");
        return false;
    }

    if layer >= texture.layers {
        log_error("TypeGPU: writeTextureLayer names layer %, but the texture has %",
                  layer, texture.layers);
        return false;
    }

    if !(texture.usage & .CopyDst) {
        log_error("TypeGPU: writeTexture needs copy-destination usage");
        return false;
    }

    if !pixels.data {
        log_error("TypeGPU: writeTexture needs pixel data");
        return false;
    }

    limits: WGPULimits;

    if wgpuDeviceGetLimits(root.device, *limits) != .Success {
        log_error("TypeGPU: could not query the device limits for a texture upload");
        return false;
    }

    if cast(u32) texture.width > limits.maxTextureDimension2D ||
       cast(u32) texture.height > limits.maxTextureDimension2D {
        log_error("TypeGPU: writeTexture dimensions % x % exceed the device limit %",
                  texture.width, texture.height, limits.maxTextureDimension2D);
        return false;
    }

    row_bytes := cast(u64) texture.width * 4;

    if row_bytes > 0xFFFF_FFFF {
        log_error("TypeGPU: writeTexture row size % does not fit u32", row_bytes);
        return false;
    }

    if cast(u64) texture.height > 0xFFFF_FFFF_FFFF_FFFF / row_bytes {
        log_error("TypeGPU: writeTexture byte count overflows u64");
        return false;
    }

    total := row_bytes * cast(u64) texture.height;

    if total != cast(u64) pixels.count {
        log_error("TypeGPU: writeTexture expects % tightly packed bytes, got %", total, pixels.count);
        return false;
    }

    destination: WGPUTexelCopyTextureInfo;
    destination.texture = cast(WGPUTexture) record.payload;
    destination.mipLevel = 0;
    destination.origin = .{ x = 0, y = 0, z = layer };
    destination.aspect = .All;

    layout: WGPUTexelCopyBufferLayout;
    layout.offset = 0;
    layout.bytesPerRow = cast(u32) row_bytes;
    layout.rowsPerImage = cast(u32) texture.height;

    size := WGPUExtent3D.{
        width = cast(u32) texture.width,
        height = cast(u32) texture.height,
        depthOrArrayLayers = 1,
    };

    wgpuQueueWriteTexture(root.queue, *destination, pixels.data, total, *layout, *size);

    return true;
}
