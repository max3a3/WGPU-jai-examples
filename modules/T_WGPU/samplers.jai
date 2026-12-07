// Root-owned comparison, filtering and non-filtering samplers. Addressing, filters and binding kind
// are recorded on the handle so named bindings can validate the exact sampler role.

#import "Math";

Sampler_Options :: struct {
    mag_filter: WGPUFilterMode = .Nearest;
    min_filter: WGPUFilterMode = .Nearest;
    mipmap_filter: WGPUMipmapFilterMode = .Nearest;
    address_u: WGPUAddressMode = .ClampToEdge;
    address_v: WGPUAddressMode = .ClampToEdge;
    address_w: WGPUAddressMode = .ClampToEdge;
    lod_min: float32 = 0.0;
    lod_max: float32 = 0.0;
    max_anisotropy: u16 = 1;
}

// A native sampler and its binding kind. The native handle is borrowed while the root record is live.
Sampler :: struct {
    root: *Root;
    record: s64 = -1;
    native_sampler: WGPUSampler;
    device: WGPUDevice;
    compare: WGPUCompareFunction;
    kind: WGPUSamplerBindingType = .Undefined;
    options: Sampler_Options;
}

// Creates an ordinary sampler from a descriptor. Nearest min/mag/mip filters produce a non-filtering
// binding; any linear filter or anisotropy above one produces a filtering binding.
createSampler :: (root: *Root, options: Sampler_Options) -> sampler: Sampler, success: bool {
    if !sampler_options_valid(options) return .{}, false;

    kind := sampler_binding_kind(options, .Undefined);

    return sampler_create(root, options, .Undefined, kind, "ordinary");
}

// Creates a comparison sampler for `textureSampleCompare`. The comparison function must be one of
// the depth comparisons; `less-equal` is the shadow-map default.
createComparisonSampler :: (root: *Root, compare := WGPUCompareFunction.LessEqual) -> sampler: Sampler, success: bool {
    if compare == .Undefined {
        log_error("TypeGPU: a comparison sampler needs a comparison function");
        return .{}, false;
    }

    options := Sampler_Options.{
        mag_filter = .Linear,
        min_filter = .Linear,
        mipmap_filter = .Nearest,
    };

    return sampler_create(root, options, compare, .Comparison, "comparison");
}

// Creates a filtering sampler with clamp-to-edge addressing and one mip level. Linear min/mag is the
// image-blur default; nearest remains available for existing callers.
createFilteringSampler :: (root: *Root, magFilter := WGPUFilterMode.Linear,
                           minFilter := WGPUFilterMode.Linear) -> sampler: Sampler, success: bool {
    if magFilter == .Undefined || minFilter == .Undefined {
        log_error("TypeGPU: a filtering sampler needs min and mag filters");
        return .{}, false;
    }

    options := Sampler_Options.{ mag_filter = magFilter, min_filter = minFilter };

    return sampler_create(root, options, .Undefined, .Filtering, "filtering");
}

// Releases the native sampler by consuming its root record. Repeated release is safe.
release :: (sampler: *Sampler) {
    if !sampler.root return;

    root := sampler.root;

    if !root.closed root_consume(root, sampler.record, .SAMPLER);

    sampler.root = null;
    sampler.record = -1;
    sampler.native_sampler = null;
    sampler.device = null;
    sampler.compare = .Undefined;
    sampler.kind = .Undefined;
    sampler.options = .{};
}

#scope_module

// The binding role implied by a sampler's effective filters. Comparison is handled by its native
// comparison function; nearest min/mag/mip and anisotropy one are non-filtering.
sampler_binding_kind :: (options: Sampler_Options, compare: WGPUCompareFunction) -> WGPUSamplerBindingType {
    if compare != .Undefined return .Comparison;
    if options.mag_filter == .Linear || options.min_filter == .Linear ||
       options.mipmap_filter == .Linear || options.max_anisotropy > 1 return .Filtering;
    return .NonFiltering;
}

#scope_file

sampler_options_valid :: (options: Sampler_Options) -> bool {
    if options.mag_filter == .Undefined || options.min_filter == .Undefined ||
       options.mipmap_filter == .Undefined {
        log_error("TypeGPU: a sampler needs min, mag and mip filters");
        return false;
    }

    if options.address_u == .Undefined || options.address_v == .Undefined ||
       options.address_w == .Undefined {
        log_error("TypeGPU: a sampler needs U, V and W address modes");
        return false;
    }

    if !Math.is_finite(options.lod_min) || !Math.is_finite(options.lod_max) ||
       options.lod_min < 0.0 || options.lod_max < options.lod_min ||
       options.max_anisotropy == 0 || options.max_anisotropy > 16 {
        log_error("TypeGPU: a sampler has invalid LOD or anisotropy settings");
        return false;
    }

    return true;
}

sampler_create :: (root: *Root, options: Sampler_Options, compare: WGPUCompareFunction,
                   kind: WGPUSamplerBindingType, label: string) -> sampler: Sampler, success: bool {
    if !root_open(root) return .{}, false;
    if !sampler_options_valid(options) return .{}, false;

    start := root_checkpoint(root);
    record, reserved := root_reserve(root, .SAMPLER, sampler_record_cleanup);

    if !reserved return .{}, false;

    desc: WGPUSamplerDescriptor;
    desc.label = to_string_view(label);
    desc.addressModeU = options.address_u;
    desc.addressModeV = options.address_v;
    desc.addressModeW = options.address_w;
    desc.magFilter = options.mag_filter;
    desc.minFilter = options.min_filter;
    desc.mipmapFilter = options.mipmap_filter;
    desc.lodMinClamp = options.lod_min;
    desc.lodMaxClamp = options.lod_max;
    desc.compare = compare;
    desc.maxAnisotropy = options.max_anisotropy;

    native_sampler := wgpuDeviceCreateSampler(root.device, *desc);

    if !native_sampler {
        root_rollback(root, start);
        log_error("TypeGPU: the device could not create a % sampler", label);
        return .{}, false;
    }

    root_publish(root, record, cast(*void) native_sampler);

    sampler.root = root;
    sampler.record = record;
    sampler.native_sampler = native_sampler;
    sampler.device = root.device;
    sampler.compare = compare;
    sampler.kind = kind;
    sampler.options = options;

    return sampler, true;
}

sampler_record_cleanup :: (record: *Resource_Record) {
    if record.payload wgpuSamplerRelease(cast(WGPUSampler) record.payload);
}
