// Sampled 2D textures and samplers for user bind groups.
//
// A texture owns its native texture and its default view; a named bind group member borrows the
// view through `Texture_View`. A sampler owns its native sampler. Bind group creation accepts only
// handles from its own device.

Texture_View :: struct {
    device: WGPUDevice;
    view: WGPUTextureView;
}

Texture :: struct {
    device: WGPUDevice;
    native_texture: WGPUTexture;
    view: Texture_View;
    width, height: u32;
    mip_levels: u32 = 1;
    format: WGPUTextureFormat = .RGBA8Unorm;
}

Sampler :: struct {
    device: WGPUDevice;
    native_sampler: WGPUSampler;
}

// Uploads RGBA8 pixels (rows packed top to bottom, no padding) into a sampled texture. With
// `mip_levels > 1` the function box-filters a full chain down to 1x1 and uploads every level; the
// default still creates and uploads one level.
create_texture_rgba8 :: (gpu: *GPU_Context, width, height: s32, pixels: [] u8,
                          label := "ogpu texture", mip_levels: s32 = 1) -> texture: Texture, success: bool {
    if !gpu_context_live(gpu) return .{}, false;

    if width <= 0 || height <= 0 {
        log_error("OGPU: the % needs a positive size, got % x %", label, width, height);
        return .{}, false;
    }

    if pixels.count != cast(s64) width * height * 4 {
        log_error("OGPU: the % needs % RGBA bytes, got %", label, cast(s64) width * height * 4,
                  pixels.count);
        return .{}, false;
    }

    if mip_levels <= 0 || mip_levels > 32 {
        log_error("OGPU: the % needs 1..32 mip levels, got %", label, mip_levels);
        return .{}, false;
    }

    if width != height || (width & (width - 1)) != 0 {
        if mip_levels != 1 {
            log_error("OGPU: a mip chain needs a square power-of-two texture, got % x %", width,
                      height);
            return .{}, false;
        }
    }

    max_levels := 1;
    size := width;
    while size > 1 {
        size /= 2;
        max_levels += 1;
    }

    if mip_levels > max_levels {
        log_error("OGPU: the % supports at most % mip levels, got %", label, max_levels,
                  mip_levels);
        return .{}, false;
    }

    texture.device = gpu.device;
    texture.width = cast(u32) width;
    texture.height = cast(u32) height;
    texture.mip_levels = cast(u32) mip_levels;
    texture.format = .RGBA8Unorm;

    desc: WGPUTextureDescriptor;
    desc.label = to_string_view(label);
    desc.usage = .TextureBinding | .CopyDst;
    desc.dimension = ._2D;
    desc.size = .{ width = texture.width, height = texture.height, depthOrArrayLayers = 1 };
    desc.format = texture.format;
    desc.mipLevelCount = cast(u32) mip_levels;
    desc.sampleCount = 1;

    texture.native_texture = wgpuDeviceCreateTexture(gpu.device, *desc);

    if !texture.native_texture {
        log_error("OGPU: the device could not create the %", label);
        return .{}, false;
    }

    source := pixels;
    generated: [..] u8;

    if mip_levels > 1 {
        generated = create_mip_chain(pixels, width, mip_levels);
        if !generated.data {
            destroy_texture(*texture);
            return .{}, false;
        }
        source = generated;
    }

    defer if generated.data array_free(generated);

    level_width, level_height := width, height;
    level_offset: s64;

    for level: 0..mip_levels - 1 {
        level_bytes := cast(u64) level_width * cast(u64) level_height * 4;

        destination: WGPUTexelCopyTextureInfo;
        destination.texture = texture.native_texture;
        destination.mipLevel = cast(u32) level;
        destination.aspect = .All;

        layout: WGPUTexelCopyBufferLayout;
        layout.bytesPerRow = cast(u32) level_width * 4;
        layout.rowsPerImage = cast(u32) level_height;

        extent := WGPUExtent3D.{ cast(u32) level_width, cast(u32) level_height, 1 };
        wgpuQueueWriteTexture(gpu.queue, *destination, source.data + level_offset, level_bytes,
                              *layout, *extent);

        level_offset += cast(s64) level_bytes;
        level_width /= 2;
        level_height /= 2;
    }

    texture.view.device = gpu.device;
    texture.view.view = wgpuTextureCreateView(texture.native_texture, null);

    if !texture.view.view {
        log_error("OGPU: could not create the % view", label);
        destroy_texture(*texture);
        return .{}, false;
    }

    return texture, true;
}

// Clamp-to-edge sampler. Filtering defaults to nearest so existing callers keep the upstream plain
// sampler; pass explicit filters for textures that should interpolate.
// Builds a tightly packed RGBA8 chain: the base level copied verbatim, then one 2x2 box average per
// level (rounding half up). The caller frees the returned bytes.
create_mip_chain :: (base: [] u8, size, levels: s32) -> chain: [..] u8 {
    if size <= 0 || (size & (size - 1)) != 0 {
        log_error("OGPU: a mip chain needs a positive power-of-two size, got %", size);
        return chain;
    }

    max_levels := 1;
    remaining := size;
    while remaining > 1 {
        remaining /= 2;
        max_levels += 1;
    }

    if levels <= 0 || levels > max_levels {
        log_error("OGPU: the mip chain needs 1..% levels, got %", max_levels, levels);
        return chain;
    }

    if cast(u64) size * cast(u64) size > 0x7FFF_FFFF_FFFF_FFFF / 4 {
        log_error("OGPU: the % x % mip base overflows a byte count", size, size);
        return chain;
    }

    required := cast(s64) size * size * 4;

    if base.count < required {
        log_error("OGPU: the mip chain needs % base bytes, got %", required, base.count);
        return chain;
    }

    width := size;
    total := 0;
    for level: 0..levels - 1 {
        total += cast(s64) width * cast(s64) width * 4;
        width /= 2;
    }

    chain.count = total;
    chain.data = cast(*u8) alloc(total);
    if !chain.data {
        chain.count = 0;
        return chain;
    }

    memcpy(chain.data, base.data, cast(s64) size * size * 4);

    source_width := size;
    source_offset: s64;
    destination_offset := cast(s64) source_width * source_width * 4;

    for level: 1..levels - 1 {
        next_width := source_width / 2;

        for y: 0..next_width - 1 {
            for x: 0..next_width - 1 {
                for channel: 0..3 {
                    sx := x * 2;
                    sy := y * 2;
                    a := chain.data[source_offset + (cast(s64) sy * source_width + sx) * 4 + channel];
                    b := chain.data[source_offset + (cast(s64) sy * source_width + sx + 1) * 4 + channel];
                    c := chain.data[source_offset + (cast(s64) (sy + 1) * source_width + sx) * 4 + channel];
                    d := chain.data[source_offset + (cast(s64) (sy + 1) * source_width + sx + 1) * 4 + channel];
                    chain.data[destination_offset + (cast(s64) y * next_width + x) * 4 + channel] =
                        cast(u8) ((cast(u32) a + b + c + d + 2) / 4);
                }
            }
        }

        source_offset = destination_offset;
        destination_offset += cast(s64) next_width * next_width * 4;
        source_width = next_width;
    }

    return chain;
}

create_sampler :: (gpu: *GPU_Context, label := "ogpu sampler",
                   mag_filter := WGPUFilterMode.Nearest,
                   min_filter := WGPUFilterMode.Nearest,
                   mipmap_filter := WGPUMipmapFilterMode.Nearest,
                   address_u := WGPUAddressMode.ClampToEdge,
                   address_v := WGPUAddressMode.ClampToEdge,
                   address_w := WGPUAddressMode.ClampToEdge) -> sampler: Sampler, success: bool {
    if !gpu_context_live(gpu) return .{}, false;

    desc: WGPUSamplerDescriptor;
    desc.label = to_string_view(label);
    desc.addressModeU = address_u;
    desc.addressModeV = address_v;
    desc.addressModeW = address_w;
    desc.magFilter = mag_filter;
    desc.minFilter = min_filter;
    desc.mipmapFilter = mipmap_filter;
    desc.lodMinClamp = 0.0;
    desc.lodMaxClamp = 32.0;
    desc.maxAnisotropy = 1;

    sampler.device = gpu.device;
    sampler.native_sampler = wgpuDeviceCreateSampler(gpu.device, *desc);

    if !sampler.native_sampler {
        log_error("OGPU: the device could not create the %", label);
        return .{}, false;
    }

    return sampler, true;
}

// Releases the view and texture. Repeated destruction is safe.
destroy_texture :: (texture: *Texture) {
    if texture.view.view wgpuTextureViewRelease(texture.view.view);
    if texture.native_texture wgpuTextureRelease(texture.native_texture);

    texture.* = .{};
}

destroy_sampler :: (sampler: *Sampler) {
    if sampler.native_sampler wgpuSamplerRelease(sampler.native_sampler);

    sampler.* = .{};
}
