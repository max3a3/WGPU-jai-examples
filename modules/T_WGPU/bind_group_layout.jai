// Shared bind group layouts with named, typed entries.
//
// A layout describes its bindings once: each has a WGSL name, a visibility and either a uniform
// record schema with the host type used to create the uniform, a sampled depth/colour texture, a
// colour/integer storage texture, a filtering/non-filtering sampler or a comparison sampler. Binding
// numbers follow declaration order. The same list creates the native layout and emits the WGSL
// declarations, so the shader text and the native layout cannot drift apart. Creating a group from
// the matching entries is in `bind_group_entries.jai`.
//
// ```jai
// bindings: [2] tgpu.Uniform_Binding;
// bindings = .[
//     tgpu.uniformBinding("camera", Camera_Data, camera_record),
//     tgpu.uniformBinding("transform", Transform_Data, transform_record),
// ];
// layout, ok := tgpu.bindGroupLayout(root, bindings);
// group, ok := tgpu.createBindGroup(root, layout, .[
//     tgpu.namedEntry("camera", camera),
//     tgpu.namedEntry("transform", transform),
// ]);
// ```

// A root-owned native layout plus the declarations it was built from. The root owns the native
// layout; groups created through it borrow the same ledger record.
Shared_Bind_Group_Layout :: struct {
    root: *Root;
    record: s64 = -1;
    native_layout: WGPUBindGroupLayout;
    device: WGPUDevice;
    binding_count: s64;
    bindings: [MAX_UNIFORM_BINDINGS] Uniform_Binding;
}

// Creates the native layout once. Names, records and host types are validated here; binding
// numbers are the declaration order of `bindings`.
bindGroupLayout :: (root: *Root, bindings: [] Uniform_Binding) -> layout: Shared_Bind_Group_Layout, success: bool {
    if !root_open(root) return .{}, false;

    if bindings.count <= 0 || bindings.count > MAX_UNIFORM_BINDINGS {
        log_error("TypeGPU: a shared layout needs 1 to % bindings, got %", MAX_UNIFORM_BINDINGS, bindings.count);
        return .{}, false;
    }

    native_entries: [MAX_UNIFORM_BINDINGS] WGPUBindGroupLayoutEntry;

    for binding: bindings {
        index := it_index;

        if !valid_wgsl_name(binding.name) {
            log_error("TypeGPU: '%' is not a usable WGSL name for a bind group binding", binding.name);
            return .{}, false;
        }

        if binding.visibility == .None {
            log_error("TypeGPU: the binding '%' has no shader visibility", binding.name);
            return .{}, false;
        }

        if !shared_texture_binding_valid(binding) return .{}, false;

        if binding.kind == .STORAGE_TEXTURE_2D && (binding.visibility & .Vertex) != 0 {
            log_error("TypeGPU: the storage texture binding '%' cannot be visible to the vertex stage", binding.name);
            return .{}, false;
        }

        if binding.atomic &&
           (binding.kind != .STORAGE_BUFFER || binding.host_type != type_info(u32) ||
            binding.access != .READ_WRITE || binding.visibility != .Compute) {
            log_error("TypeGPU: the atomic qualifier on '%' needs a compute-only read-write u32 storage binding",
                      binding.name);
            return .{}, false;
        }

        if binding.kind == .STORAGE_BUFFER {
            if binding.access != .READ_ONLY && binding.access != .READ_WRITE {
                log_error("TypeGPU: the storage buffer binding '%' has an invalid access mode", binding.name);
                return .{}, false;
            }

            if binding.access == .READ_WRITE && binding.visibility != .Compute {
                log_error("TypeGPU: the read-write storage buffer binding '%' needs compute visibility", binding.name);
                return .{}, false;
            }

            if binding_is_struct_storage(binding) {
                layout, derived := storage_layout_derive(binding.host_type);

                defer storage_layout_free(*layout);

                if !derived return .{}, false;

                if binding.element_count <= 0 || binding.element_count > 0xFFFF_FFFF ||
                   binding.binding_size == 0 ||
                   binding.binding_size != cast(u64) (binding.element_count * layout.array_stride) {
                    log_error("TypeGPU: the storage buffer binding '%' has an invalid struct element count or size", binding.name);
                    return .{}, false;
                }
            } else if !scalar_storage_wgsl_info(binding.host_type).count ||
                      binding.element_count <= 0 || binding.element_count > 0xFFFF_FFFF ||
                      binding.binding_size == 0 ||
                      binding.binding_size != scalar_storage_byte_size(binding.element_count) {
                log_error("TypeGPU: the storage buffer binding '%' has an invalid scalar type, count or size", binding.name);
                return .{}, false;
            }

            if !storage_size_supported(root, binding.binding_size) return .{}, false;
        }

        if binding.kind == .UNIFORM {
            if binding.record.field_count > 0 {
                if !uniformRecordMatchesInfo(binding.record, binding.host_type) return .{}, false;
            } else if !scalar_uniform_binding_valid(binding) {
                return .{}, false;
            }
        }

        for prior: 0..index - 1 {
            earlier := bindings[prior];

            if earlier.name == binding.name {
                log_error("TypeGPU: the binding name '%' is declared twice", binding.name);
                return .{}, false;
            }

            if shared_binding_wgsl_name(earlier) == shared_binding_wgsl_name(binding) {
                log_error("TypeGPU: bindings '%' and '%' lower to the same WGSL name", earlier.name, binding.name);
                return .{}, false;
            }

            if binding.kind == .UNIFORM && earlier.kind == .UNIFORM &&
               earlier.record.field_count > 0 && binding.record.field_count > 0 &&
               earlier.record.name == binding.record.name &&
               !uniform_records_equal(earlier.record, binding.record) {
                log_error("TypeGPU: two records are both named '%' with different layouts", binding.record.name);
                return .{}, false;
            }
        }

        native_entries[index].binding = cast(u32) index;
        native_entries[index].visibility = binding.visibility;

        if binding.kind == .UNIFORM {
            native_entries[index].buffer.type = .Uniform;
            native_entries[index].buffer.hasDynamicOffset = 0;
            native_entries[index].buffer.minBindingSize = cast(u64) uniform_binding_size(binding);
        } else if binding.kind == .STORAGE_BUFFER {
            native_entries[index].buffer.type = .ReadOnlyStorage;
            if binding.access == .READ_WRITE native_entries[index].buffer.type = .Storage;
            native_entries[index].buffer.hasDynamicOffset = 0;
            native_entries[index].buffer.minBindingSize = binding.binding_size;
        } else if binding.kind == .DEPTH_CUBE {
            native_entries[index].texture.sampleType = .Depth;
            native_entries[index].texture.viewDimension = .Cube;
            native_entries[index].texture.multisampled = 0;
        } else if binding.kind == .TEXTURE_2D {
            native_entries[index].texture.sampleType = binding.texture_sample_type;
            native_entries[index].texture.viewDimension = ._2D;
            native_entries[index].texture.multisampled = 0;
        } else if binding.kind == .TEXTURE_CUBE {
            native_entries[index].texture.sampleType = binding.texture_sample_type;
            native_entries[index].texture.viewDimension = .Cube;
            native_entries[index].texture.multisampled = 0;
        } else if binding.kind == .STORAGE_TEXTURE_2D {
            native_entries[index].storageTexture.access = binding.texture_access;
            native_entries[index].storageTexture.format = binding.texture_format;
            native_entries[index].storageTexture.viewDimension = ._2D;
        } else if binding.kind == .COMPARISON_SAMPLER {
            native_entries[index].sampler.type = .Comparison;
        } else if binding.kind == .FILTERING_SAMPLER {
            native_entries[index].sampler.type = .Filtering;
        } else if binding.kind == .NON_FILTERING_SAMPLER {
            native_entries[index].sampler.type = .NonFiltering;
        } else {
            log_error("TypeGPU: the binding '%' has an unsupported kind", binding.name);
            return .{}, false;
        }

        layout.bindings[index] = binding;
    }

    layout.binding_count = bindings.count;

    desc: WGPUBindGroupLayoutDescriptor;
    desc.label = to_string_view("TypeGPU shared bind group layout");
    desc.entryCount = cast(u64) bindings.count;
    desc.entries = native_entries.data;

    start := root_checkpoint(root);
    record, reserved := root_reserve(root, .BIND_GROUP_LAYOUT, shared_layout_cleanup);

    if !reserved return .{}, false;

    native_layout := wgpuDeviceCreateBindGroupLayout(root.device, *desc);

    if !native_layout {
        root_rollback(root, start);
        log_error("TypeGPU: the device could not create the shared bind group layout");
        return .{}, false;
    }

    root_publish(root, record, cast(*void) native_layout);

    layout.root = root;
    layout.record = record;
    layout.native_layout = native_layout;
    layout.device = root.device;

    return layout, true;
}

// Releases the native layout. Groups and pipelines built from it must already be released or be
// destroyed by the root first. Repeated release is safe.
release :: (layout: *Shared_Bind_Group_Layout) {
    if !layout.root return;

    root := layout.root;

    if !root.closed root_consume(root, layout.record, .BIND_GROUP_LAYOUT);

    layout.root = null;
    layout.record = -1;
    layout.native_layout = null;
    layout.device = null;
    layout.binding_count = 0;
}

#scope_module

// The byte size a uniform binding requires: the record stride, or the scalar's own size.
uniform_binding_size :: (binding: Uniform_Binding) -> s64 {
    if binding.record.field_count > 0 return binding.record.stride;

    return cast(s64) binding.binding_size;
}

// The WGSL type a uniform binding declares, or empty when the binding is malformed.
uniform_binding_wgsl_type :: (binding: Uniform_Binding) -> string {
    if binding.record.field_count > 0 return binding.record.name;

    return binding.wgsl_type;
}

// Checks a scalar binding's direct type against the host type that created it.
scalar_uniform_binding_valid :: (binding: Uniform_Binding) -> bool {
    expected := wgsl_uniform_type_info(binding.host_type);

    if !expected.count || expected != binding.wgsl_type ||
       binding.binding_size != cast(u64) binding.host_type.runtime_size {
        log_error("TypeGPU: the scalar uniform binding '%' does not match its host type", binding.name);
        return false;
    }

    return true;
}

shared_binding_wgsl_name :: (binding: Uniform_Binding) -> string {
    if binding.name != "sampler" return binding.name;
    if binding.kind == .COMPARISON_SAMPLER || binding.kind == .FILTERING_SAMPLER ||
       binding.kind == .NON_FILTERING_SAMPLER return "tgpu_sampler";
    return binding.name;
}

shared_texture_binding_valid :: (binding: Uniform_Binding) -> bool {
    if binding.kind == .TEXTURE_CUBE {
        if binding.texture_sample_type == .Float && binding.texture_format == .RGBA8Unorm return true;
    } else if binding.kind == .TEXTURE_2D {
        if (binding.texture_sample_type == .Float && binding.texture_format == .RGBA8Unorm) ||
           (binding.texture_sample_type == .Uint && binding.texture_format == .R32Uint) return true;
    } else if binding.kind == .STORAGE_TEXTURE_2D {
        if binding.texture_format == .RGBA8Unorm && binding.texture_access == .WriteOnly return true;
        if binding.texture_format == .R32Uint &&
           (binding.texture_access == .WriteOnly || binding.texture_access == .ReadOnly) return true;
    } else {
        return true;
    }

    log_error("TypeGPU: the texture binding '%' has an unsupported format, sample type or access combination",
              binding.name);
    return false;
}
#scope_file

shared_layout_cleanup :: (record: *Resource_Record) {
    if record.payload wgpuBindGroupLayoutRelease(cast(WGPUBindGroupLayout) record.payload);
}
