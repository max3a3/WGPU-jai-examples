// Named shared-layout binding descriptors.
//
// A layout describes its bindings once: each has a WGSL name, a visibility and either a uniform
// record schema with the host type used to create the uniform, a scalar uniform type, a sampled
// depth/colour texture, a colour/integer storage texture, a filtering/non-filtering sampler or a
// comparison sampler. Binding numbers follow declaration order. The layout factory and native
// creation are in `bind_group_layout.jai`; entries are in `bind_group_entries.jai`.

MAX_UNIFORM_BINDINGS :: 8;

// What one named shared-layout binding refers to: a uniform record, sampled colour/depth texture,
// colour/integer storage texture, scalar storage buffer, sampler or comparison sampler.
Shared_Binding_Kind :: enum {
    UNIFORM;
    DEPTH_CUBE;
    COMPARISON_SAMPLER;
    TEXTURE_2D;
    TEXTURE_CUBE;
    STORAGE_TEXTURE_2D;
    STORAGE_BUFFER;
    FILTERING_SAMPLER;
    NON_FILTERING_SAMPLER;
}

// One named entry in a shared layout. A uniform carries its host type and record schema; texture and
// sampler kinds carry their name, visibility and concrete resource. Texture format/sample/access
// metadata is shared by native layout creation, WGSL emission and concrete entry validation.
Uniform_Binding :: struct {
    name: string;
    record: Uniform_Record;
    host_type: *Type_Info;
    visibility: WGPUShaderStage = .Vertex;
    kind: Shared_Binding_Kind = .UNIFORM;
    element_count: s64;
    binding_size: u64;
    access: Storage_Buffer_Access = .READ_ONLY;
    texture_format: WGPUTextureFormat = .RGBA8Unorm;
    texture_sample_type: WGPUTextureSampleType = .Float;
    texture_access: WGPUStorageTextureAccess = .WriteOnly;
    // A scalar uniform's direct WGSL type. Empty for record uniforms, which use `record.name`.
    wgsl_type: string;
    // Atomic scalar storage is declared as `array<atomic<u32>, N>`.
    atomic: bool;
}

// Describes one binding from its host type, WGSL name and record schema.
uniformBinding :: (name: string, $T: Type, record: Uniform_Record, visibility := WGPUShaderStage.Vertex) -> Uniform_Binding {
    return .{ name = name, record = record, host_type = type_info(T), visibility = visibility };
}

// Describes a scalar uniform binding such as `var<uniform> flip: u32` from its host type alone.
uniformBinding :: (name: string, $T: Type, visibility: WGPUShaderStage) -> Uniform_Binding {
    wgsl_type := wgsl_uniform_type(T);

    if !wgsl_type.count {
        log_error("TypeGPU: no WGSL uniform mapping for the scalar binding '%'", name);
        return .{ name = name };
    }

    return .{
        name = name,
        host_type = type_info(T),
        visibility = visibility,
        binding_size = cast(u64) size_of(T),
        wgsl_type = wgsl_type,
    };
}

// A sampled `texture_depth_cube` binding, emitted as that WGSL type.
depthCubeBinding :: (name: string, visibility := WGPUShaderStage.Fragment) -> Uniform_Binding {
    return .{ name = name, visibility = visibility, kind = .DEPTH_CUBE };
}

// A `sampler_comparison` binding for `textureSampleCompare`.
comparisonSamplerBinding :: (name: string, visibility := WGPUShaderStage.Fragment) -> Uniform_Binding {
    return .{ name = name, visibility = visibility, kind = .COMPARISON_SAMPLER };
}

// A sampled `texture_2d<f32>` binding. The current colour-texture contract is `RGBA8Unorm`.
texture2DBinding :: (name: string, visibility := WGPUShaderStage.Fragment) -> Uniform_Binding {
    return .{ name = name, visibility = visibility, kind = .TEXTURE_2D };
}

// A sampled `texture_cube<f32>` binding. The current cube contract is `RGBA8Unorm`.
textureCubeBinding :: (name: string, visibility := WGPUShaderStage.Fragment) -> Uniform_Binding {
    return .{ name = name, visibility = visibility, kind = .TEXTURE_CUBE,
              texture_format = .RGBA8Unorm, texture_sample_type = .Float };
}

// A sampled 2D texture with an explicit WGSL sample type and concrete format.
texture2DBinding :: (name: string, sample_type: WGPUTextureSampleType, format: WGPUTextureFormat,
                    visibility: WGPUShaderStage) -> Uniform_Binding {
    return .{
        name = name,
        visibility = visibility,
        kind = .TEXTURE_2D,
        texture_format = format,
        texture_sample_type = sample_type,
    };
}

// A write-only `texture_storage_2d<rgba8unorm, write>` binding.
storageTexture2DBinding :: (name: string, visibility := WGPUShaderStage.Compute) -> Uniform_Binding {
    return .{ name = name, visibility = visibility, kind = .STORAGE_TEXTURE_2D };
}

// A 2D storage texture with an explicit format and access mode.
storageTexture2DBinding :: (name: string, format: WGPUTextureFormat, access: WGPUStorageTextureAccess,
                           visibility: WGPUShaderStage) -> Uniform_Binding {
    return .{
        name = name,
        visibility = visibility,
        kind = .STORAGE_TEXTURE_2D,
        texture_format = format,
        texture_access = access,
    };
}

// A filtering `sampler` binding for ordinary texture sampling.
filteringSamplerBinding :: (name: string, visibility := WGPUShaderStage.Fragment) -> Uniform_Binding {
    return .{ name = name, visibility = visibility, kind = .FILTERING_SAMPLER };
}

// A nearest/non-filtering `sampler` binding for integer gathers.
nonFilteringSamplerBinding :: (name: string, visibility := WGPUShaderStage.Compute) -> Uniform_Binding {
    return .{ name = name, visibility = visibility, kind = .NON_FILTERING_SAMPLER };
}

// Declares a storage array of `count` elements. A scalar `u32`/`s32` type is a fixed-length scalar
// array; a struct type is a reflected `Mutable(T)` element array, declared as a runtime-sized WGSL
// array with `count` as the minimum required length. Read-write arrays are compute-only; read-only
// arrays may use any stage visibility supported by the device.
storageBufferBinding :: (name: string, $T: Type, count: s64, access: Storage_Buffer_Access,
                         visibility := WGPUShaderStage.Compute) -> Uniform_Binding {
    binding := Uniform_Binding.{
        name = name,
        host_type = type_info(T),
        visibility = visibility,
        kind = .STORAGE_BUFFER,
        element_count = count,
        access = access,
    };

    if scalar_storage_wgsl_info(type_info(T)).count {
        binding.binding_size = scalar_storage_byte_size(count);
        return binding;
    }

    layout, derived := storage_layout_derive(type_info(T));

    defer storage_layout_free(*layout);

    if !derived return .{ name = name };

    if count <= 0 || count > 0xFFFF_FFFF {
        log_error("TypeGPU: the storage binding '%' needs a positive element count", name);
        return .{ name = name };
    }

    binding.binding_size = cast(u64) (count * layout.array_stride);
    return binding;
}

// Declares a compute-only `array<atomic<u32>, count>` storage binding. Entries use a
// `Scalar_Storage(u32)` of the same count; read-write access is implied.
atomicU32StorageBinding :: (name: string, count: s64,
                            visibility := WGPUShaderStage.Compute) -> Uniform_Binding {
    return .{
        name = name,
        host_type = type_info(u32),
        visibility = visibility,
        kind = .STORAGE_BUFFER,
        element_count = count,
        binding_size = scalar_storage_byte_size(count),
        access = .READ_WRITE,
        atomic = true,
    };
}

// True for a storage binding whose elements are a reflected struct rather than a scalar.
binding_is_struct_storage :: (binding: Uniform_Binding) -> bool {
    return binding.kind == .STORAGE_BUFFER && binding.host_type &&
           binding.host_type.type == .STRUCT && !scalar_storage_wgsl_info(binding.host_type).count;
}

// A resource supplied for one named binding. `host_type` is checked against a uniform entry, so a
// uniform of another record type is rejected; texture and sampler entries check their concrete kind.
Named_Entry :: struct {
    name: string;
    buffer: Buffer;
    host_type: *Type_Info;
    record: Uniform_Record;
    element_count: s64;
    texture_view: Texture_View;
    sampler: Sampler;
    kind: Shared_Binding_Kind = .UNIFORM;
}

namedEntry :: (name: string, uniform: $U/Typed_Uniform) -> Named_Entry {
    return .{ name = name, buffer = uniform.buffer, host_type = type_info(U.T), record = uniform.record };
}

// Supplies a typed scalar array for a `storageBufferBinding`.
namedStorageEntry :: (name: string, storage: $S/Scalar_Storage) -> Named_Entry {
    return .{
        name = name,
        buffer = storage.buffer,
        host_type = type_info(S.T),
        element_count = storage.count,
        kind = .STORAGE_BUFFER,
    };
}

// Supplies a reflected struct array for a `storageBufferBinding`.
namedStorageEntry :: (name: string, storage: $M/Mutable) -> Named_Entry {
    return .{
        name = name,
        buffer = storage.buffer,
        host_type = type_info(M.T),
        element_count = storage.count,
        kind = .STORAGE_BUFFER,
    };
}

// Supplies the sampled depth cube for a `depthCubeBinding`.
namedDepthCubeEntry :: (name: string, view: Texture_View) -> Named_Entry {
    return .{ name = name, texture_view = view, kind = .DEPTH_CUBE };
}

// Supplies the comparison sampler for a `comparisonSamplerBinding`.
namedSamplerEntry :: (name: string, sampler: Sampler) -> Named_Entry {
    return .{ name = name, sampler = sampler, kind = .COMPARISON_SAMPLER };
}

// Supplies an explicit root-owned cube view for a sampled cube binding.
namedTextureCubeEntry :: (name: string, view: Texture_View) -> Named_Entry {
    return .{ name = name, texture_view = view, kind = .TEXTURE_CUBE };
}

// Supplies a texture's borrowed default view for a sampled colour binding.
namedTexture2DEntry :: (name: string, texture: Texture) -> Named_Entry {
    return .{ name = name, texture_view = default_texture_view(texture), kind = .TEXTURE_2D };
}

// Supplies an explicit root-owned view for a sampled colour binding.
namedTexture2DEntry :: (name: string, view: Texture_View) -> Named_Entry {
    return .{ name = name, texture_view = view, kind = .TEXTURE_2D };
}

// Supplies a texture's borrowed default view for a write-only storage binding.
namedStorageTexture2DEntry :: (name: string, texture: Texture) -> Named_Entry {
    return .{ name = name, texture_view = default_texture_view(texture), kind = .STORAGE_TEXTURE_2D };
}

// Supplies an explicit root-owned view for a write-only storage binding.
namedStorageTexture2DEntry :: (name: string, view: Texture_View) -> Named_Entry {
    return .{ name = name, texture_view = view, kind = .STORAGE_TEXTURE_2D };
}

// Supplies the filtering sampler for a `filteringSamplerBinding`.
namedFilteringSamplerEntry :: (name: string, sampler: Sampler) -> Named_Entry {
    return .{ name = name, sampler = sampler, kind = .FILTERING_SAMPLER };
}

// Supplies a nearest/non-filtering sampler for integer gathers.
namedNonFilteringSamplerEntry :: (name: string, sampler: Sampler) -> Named_Entry {
    return .{ name = name, sampler = sampler, kind = .NON_FILTERING_SAMPLER };
}
