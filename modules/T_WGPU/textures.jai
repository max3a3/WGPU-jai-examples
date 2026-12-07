// Textures and their views. A texture owns one default view; the root ledger owns both.
//
// The wrapper records the size, format, sample count and usage so callers can recreate targets
// without re-deriving them. `release` is safe to repeat and invalidates the stored view.

Texture_Options :: struct {
    width: s32;
    height: s32;
    format: WGPUTextureFormat;
    usage: WGPUTextureUsage = .RenderAttachment;
    sample_count: u32 = 1;
    layers: u32 = 1;
    label: string = "TypeGPU texture";
}

// A native texture plus its default whole-texture view. The native handles are borrowed while the
// root records are live.
Texture :: struct {
    root: *Root;
    record: s64 = -1;
    view_record: s64 = -1;
    native_texture: WGPUTexture;
    native_view: WGPUTextureView;
    width: s32;
    height: s32;
    format: WGPUTextureFormat;
    sample_count: u32;
    layers: u32 = 1;
    usage: WGPUTextureUsage;
    device: WGPUDevice;
}

// An additional view of a texture. The root owns it; the texture it views must stay alive.
// `texture_record` identifies the source texture for liveness checks, and the dimension, aspect,
// format and sample count are what bind group and attachment validation read.
Texture_View :: struct {
    root: *Root;
    record: s64 = -1;
    native_view: WGPUTextureView;
    texture_record: s64 = -1;
    dimension: WGPUTextureViewDimension = .Undefined;
    aspect: WGPUTextureAspect = .All;
    format: WGPUTextureFormat = .Undefined;
    sample_count: u32 = 1;
    usage: WGPUTextureUsage;
}

// Creates a texture and its default view in one root-ledger transaction. Sizes must be positive,
// the format defined, the usage non-empty, and the sample count one of 1, 2, 4 or 8.
createTexture :: (root: *Root, options: Texture_Options) -> texture: Texture, success: bool {
    if !root_open(root) return .{}, false;

    if options.width <= 0 || options.height <= 0 {
        log_error("TypeGPU: a texture needs a positive size, got % x %", options.width, options.height);
        return .{}, false;
    }

    if options.format == .Undefined {
        log_error("TypeGPU: a texture needs a defined format");
        return .{}, false;
    }

    if !texture_sample_count_valid(options.sample_count) {
        log_error("TypeGPU: % samples is not a valid texture sample count", options.sample_count);
        return .{}, false;
    }

    if options.layers == 0 {
        log_error("TypeGPU: a texture needs at least one layer");
        return .{}, false;
    }

    if options.usage == .None {
        log_error("TypeGPU: a texture needs at least one usage");
        return .{}, false;
    }

    start := root_checkpoint(root);

    record, reserved := root_reserve(root, .TEXTURE, texture_record_cleanup);

    if !reserved return .{}, false;

    desc: WGPUTextureDescriptor;
    desc.label = to_string_view(options.label);
    desc.usage = options.usage;
    desc.dimension = ._2D;
    desc.size = .{ width = cast(u32) options.width, height = cast(u32) options.height, depthOrArrayLayers = options.layers };
    desc.format = options.format;
    desc.mipLevelCount = 1;
    desc.sampleCount = options.sample_count;

    native_texture := wgpuDeviceCreateTexture(root.device, *desc);

    if !native_texture {
        root_rollback(root, start);
        log_error("TypeGPU: the device could not create a % x % texture", options.width, options.height);
        return .{}, false;
    }

    root_publish(root, record, cast(*void) native_texture);

    texture.root = root;
    texture.record = record;
    texture.native_texture = native_texture;
    texture.width = options.width;
    texture.height = options.height;
    texture.format = options.format;
    texture.sample_count = options.sample_count;
    texture.layers = options.layers;
    texture.usage = options.usage;
    texture.device = root.device;

    // A layered texture's default view spans every layer, as a 2D array view.
    view, view_ok := createTextureView(root, texture);

    if !view_ok {
        root_rollback(root, start);
        return .{}, false;
    }

    texture.view_record = view.record;
    texture.native_view = view.native_view;

    return texture, true;
}

// Creates one more view of a live texture. A null descriptor means the whole texture, as for the
// default view. The texture must outlive the returned view.
createTextureView :: (root: *Root, texture: Texture, descriptor: *WGPUTextureViewDescriptor = null) -> view: Texture_View, success: bool {
    if !root_open(root) return .{}, false;

    if texture.root != root {
        log_error("TypeGPU: the texture belongs to a different root");
        return .{}, false;
    }

    if !root_record(root, texture.record, .TEXTURE) {
        log_error("TypeGPU: createTextureView on a released texture");
        return .{}, false;
    }

    dimension := WGPUTextureViewDimension._2D;
    if texture.layers > 1 dimension = ._2DArray;
    aspect := WGPUTextureAspect.All;
    format := texture.format;
    usage := texture.usage;
    base_layer: u32;
    layer_count := texture.layers;

    if descriptor {
        if descriptor.baseMipLevel != 0 ||
           (descriptor.mipLevelCount != WGPU_MIP_LEVEL_COUNT_UNDEFINED && descriptor.mipLevelCount != 1) {
            log_error("TypeGPU: a texture view must name its one mip level");
            return .{}, false;
        }

        if descriptor.dimension != .Undefined dimension = descriptor.dimension;
        if descriptor.aspect != .Undefined aspect = descriptor.aspect;
        if descriptor.usage != .None usage = descriptor.usage;

        if descriptor.format != .Undefined {
            if descriptor.format != texture.format {
                log_error("TypeGPU: a texture view names format %, but the texture is %",
                          descriptor.format, texture.format);
                return .{}, false;
            }

            format = descriptor.format;
        }

        base_layer = descriptor.baseArrayLayer;

        if descriptor.arrayLayerCount != WGPU_ARRAY_LAYER_COUNT_UNDEFINED {
            layer_count = descriptor.arrayLayerCount;
        }
    }

    if layer_count == 0 || base_layer >= texture.layers || layer_count > texture.layers - base_layer {
        log_error("TypeGPU: a texture view names layers % + % of a % layer texture",
                  base_layer, layer_count, texture.layers);
        return .{}, false;
    }

    if dimension == .Cube && (base_layer != 0 || layer_count != 6) {
        log_error("TypeGPU: a cube view needs all six layers starting at layer 0");
        return .{}, false;
    }

    if dimension == .Cube && texture.width != texture.height {
        log_error("TypeGPU: a cube view needs a square texture, got % x %",
                  texture.width, texture.height);
        return .{}, false;
    }

    native_view := wgpuTextureCreateView(texture.native_texture, descriptor);

    if !native_view {
        log_error("TypeGPU: the device could not create a texture view");
        return .{}, false;
    }

    record, reserved := root_reserve(root, .TEXTURE_VIEW, texture_view_record_cleanup);

    if !reserved {
        wgpuTextureViewRelease(native_view);
        return .{}, false;
    }

    root_publish(root, record, cast(*void) native_view);

    view.root = root;
    view.record = record;
    view.native_view = native_view;
    view.texture_record = texture.record;
    view.dimension = dimension;
    view.aspect = aspect;
    view.format = format;
    view.sample_count = texture.sample_count;
    view.usage = usage;

    return view, true;
}

// A single-layer 2D depth view for rendering one face of a layered shadow texture.
createDepthFaceView :: (root: *Root, texture: Texture, layer: u32) -> view: Texture_View, success: bool {
    if texture.format == .Undefined || !texture_format_is_depth(texture.format) {
        log_error("TypeGPU: a depth face view needs a depth texture, got %", texture.format);
        return .{}, false;
    }

    if texture.sample_count != 1 {
        log_error("TypeGPU: a depth face view needs a single-sample texture, got % samples", texture.sample_count);
        return .{}, false;
    }

    if !(texture.usage & .RenderAttachment) {
        log_error("TypeGPU: a depth face view needs a texture with render attachment usage");
        return .{}, false;
    }

    if layer >= texture.layers {
        log_error("TypeGPU: depth face layer % is outside the % layer texture", layer, texture.layers);
        return .{}, false;
    }

    descriptor: WGPUTextureViewDescriptor;
    descriptor.label = to_string_view("TypeGPU depth face view");
    descriptor.format = texture.format;
    descriptor.dimension = ._2D;
    descriptor.baseArrayLayer = layer;
    descriptor.arrayLayerCount = 1;
    descriptor.aspect = .DepthOnly;

    return createTextureView(root, texture, *descriptor);
}

// The cube view over all six layers of a square, single-sample depth texture. The texture must be
// sampled for the main pass to read it.
createDepthCubeView :: (root: *Root, texture: Texture) -> view: Texture_View, success: bool {
    if texture.format == .Undefined || !texture_format_is_depth(texture.format) {
        log_error("TypeGPU: a depth cube view needs a depth texture, got %", texture.format);
        return .{}, false;
    }

    if texture.sample_count != 1 {
        log_error("TypeGPU: a depth cube view needs a single-sample texture, got % samples", texture.sample_count);
        return .{}, false;
    }

    if texture.layers != 6 {
        log_error("TypeGPU: a depth cube view needs six layers, got %", texture.layers);
        return .{}, false;
    }

    if texture.width != texture.height {
        log_error("TypeGPU: a depth cube view needs a square texture, got % x %",
                  texture.width, texture.height);
        return .{}, false;
    }

    if !(texture.usage & .TextureBinding) {
        log_error("TypeGPU: a depth cube view needs sampled texture usage");
        return .{}, false;
    }

    descriptor: WGPUTextureViewDescriptor;
    descriptor.label = to_string_view("TypeGPU depth cube view");
    descriptor.format = texture.format;
    descriptor.dimension = .Cube;
    descriptor.baseArrayLayer = 0;
    descriptor.arrayLayerCount = 6;
    descriptor.aspect = .DepthOnly;

    return createTextureView(root, texture, *descriptor);
}

// Releases the default view and then the texture, consuming their root records. Copies observe the
// disposal; repeated release is safe, and the stored view is cleared.
release :: (texture: *Texture) {
    if !texture.root return;

    root := texture.root;

    if !root.closed {
        root_consume(root, texture.view_record, .TEXTURE_VIEW);
        root_consume(root, texture.record, .TEXTURE);
    }

    texture.root = null;
    texture.record = -1;
    texture.view_record = -1;
    texture.native_texture = null;
    texture.native_view = null;
    texture.width = 0;
    texture.height = 0;
    texture.format = .Undefined;
    texture.sample_count = 1;
    texture.layers = 1;
    texture.usage = .None;
    texture.device = null;
}

// Releases an extra view. The texture itself is untouched.
release :: (view: *Texture_View) {
    if !view.root return;

    root := view.root;

    if !root.closed root_consume(root, view.record, .TEXTURE_VIEW);

    view.root = null;
    view.record = -1;
    view.native_view = null;
    view.texture_record = -1;
    view.dimension = .Undefined;
    view.aspect = .All;
    view.format = .Undefined;
    view.sample_count = 1;
    view.usage = .None;
}

#scope_module

// True for a texture format with a depth aspect. Shared with bind group validation.
texture_format_is_depth :: (format: WGPUTextureFormat) -> bool {
    return format == .Depth16Unorm || format == .Depth24Plus || format == .Depth24PlusStencil8 ||
           format == .Depth32Float || format == .Depth32FloatStencil8;
}

// True for the stencil-only attachment format this module supports.
texture_format_is_stencil :: (format: WGPUTextureFormat) -> bool {
    return format == .Stencil8;
}

// The texture's existing default view as a borrowed value. It adds no ledger record and must not be
// released independently; named bindings use it only while the texture is live.
default_texture_view :: (texture: Texture) -> Texture_View {
    view: Texture_View;
    view.root = texture.root;
    view.record = texture.view_record;
    view.native_view = texture.native_view;
    view.texture_record = texture.record;
    if texture.layers > 1 view.dimension = ._2DArray;
    else view.dimension = ._2D;
    view.aspect = .All;
    view.format = texture.format;
    view.sample_count = texture.sample_count;
    view.usage = texture.usage;
    return view;
}

#scope_file

texture_sample_count_valid :: (count: u32) -> bool {
    return count == 1 || count == 2 || count == 4 || count == 8;
}

texture_record_cleanup :: (record: *Resource_Record) {
    if record.payload wgpuTextureRelease(cast(WGPUTexture) record.payload);
}

texture_view_record_cleanup :: (record: *Resource_Record) {
    if record.payload wgpuTextureViewRelease(cast(WGPUTextureView) record.payload);
}
