// A small compute-kernel slice of the upstream ComputeShader: one entry point, one group(0)
// layout interned by shape, and a caller-owned bind group created from a named resource record.
//
// The kernel owns its module, pipeline and configured bind group; it borrows the resources bound
// into that group and the layout cache. Dispatch records into an already-open native compute pass so
// the caller can submit it in the same encoder as its render pass.

Compute_Kernel_Options :: struct {
    label := "ogpu compute kernel";
    code: string;
    entry := "pick";
    cache: *Layout_Cache;
}

Compute_Kernel :: struct {
    label: string;
    module: WGPUShaderModule;
    pipeline: WGPUComputePipeline;
    layout: *Bind_Group_Layout;
    group: Bind_Group;
    max_workgroups: u32;
    dispatches: u64;
    last_workgroups: u32;
    alive: bool;
}

// Reflects `entry`, interns its group(0) layout and creates the pipeline and bind group. Only group
// 0 is supported; storage bindings follow the shader declarations and are validated by device,
// usage, size and read/write aliasing.
init_compute_kernel :: (kernel: *Compute_Kernel, gpu: *GPU_Context, options: Compute_Kernel_Options,
                        resources: $R) -> bool {
    if !kernel return false;

    // Re-initializing a live kernel would leak its module, pipeline and bind group.
    if kernel.alive {
        log_error("OGPU: the compute kernel '%' is already initialized", kernel.label);
        return false;
    }

    if !gpu_context_live(gpu) {
        log_error("OGPU: a compute kernel needs a live GPU context");
        return false;
    }

    if !options.code.count {
        log_error("OGPU: a compute kernel needs source code");
        return false;
    }

    if !options.cache || options.cache.device != gpu.device {
        log_error("OGPU: a compute kernel needs a layout cache for this device");
        return false;
    }

    kernel.* = .{};
    success: bool;
    defer { if !success destroy_compute_kernel(kernel); }

    limits: WGPULimits;

    if wgpuDeviceGetLimits(gpu.device, *limits) != .Success {
        log_error("OGPU: could not query device limits for the compute kernel");
        return false;
    }

    reflection, parsed := tgpu.reflectWGSL(options.code);

    if !parsed return false;

    defer tgpu.release(*reflection);

    if !tgpu.wgslHasStageEntry(*reflection, options.entry, .Compute) {
        log_error("OGPU: the compute source has no '@compute %' entry", options.entry);
        return false;
    }

    if !tgpu.selectWGSLComputeInterfaces(*reflection, options.entry) return false;

    declared := tgpu.wgslDeclaredBindings(*reflection);
    defer array_free(declared);

    bindings: [..] Shader_User_Binding;
    defer array_free(bindings);
    entries: [..] Bind_Group_Entry;
    defer array_free(entries);

    for index: 0..reflection.binding_count - 1 {
        reflected := reflection.bindings[index];

        if reflected.group != 0 {
            log_error("OGPU: the compute binding '%' uses group %; only group 0 is supported",
                      reflected.name, reflected.group);
            return false;
        }

        binding := shader_user_binding(reflected);
        array_add(*bindings, binding);
        array_add(*entries, Bind_Group_Entry.{
            binding = binding.binding,
            visibility = binding.visibility,
            min_size = binding.min_size,
            buffer_kind = binding.buffer_kind,
            resource_kind = binding.resource_kind,
        });
    }

    if entries.count == 0 {
        log_error("OGPU: the compute entry '%' has no active bindings", options.entry);
        return false;
    }

    interned: bool;
    kernel.layout, interned = intern_bind_group_layout(options.cache, 0, entries);

    if !interned return false;

    wgsl: WGPUShaderSourceWGSL;
    wgsl.code = to_string_view(options.code);

    module_desc: WGPUShaderModuleDescriptor;
    module_desc.label = to_string_view(options.label);
    module_desc.nextInChain = *wgsl.chain;

    kernel.module = wgpuDeviceCreateShaderModule(gpu.device, *module_desc);

    if !kernel.module {
        log_error("OGPU: the device could not create the compute shader module");
        return false;
    }

    layouts: [1] WGPUBindGroupLayout;
    layouts[0] = kernel.layout.native_layout;

    layout_desc: WGPUPipelineLayoutDescriptor;
    layout_desc.label = to_string_view(options.label);
    layout_desc.bindGroupLayoutCount = 1;
    layout_desc.bindGroupLayouts = layouts.data;

    pipeline_layout := wgpuDeviceCreatePipelineLayout(gpu.device, *layout_desc);

    if !pipeline_layout {
        log_error("OGPU: the device could not create the compute pipeline layout");
        return false;
    }

    defer wgpuPipelineLayoutRelease(pipeline_layout);

    desc: WGPUComputePipelineDescriptor;
    desc.label = to_string_view(options.label);
    desc.layout = pipeline_layout;
    desc.compute.module = kernel.module;
    desc.compute.entryPoint = to_string_view(options.entry);

    kernel.pipeline = wgpuDeviceCreateComputePipeline(gpu.device, *desc);

    if !kernel.pipeline {
        log_error("OGPU: the device could not create the compute pipeline");
        return false;
    }

    group, group_ok := named_create_bind_group(gpu.device, 0, declared, bindings, kernel.layout,
                                               resources);

    if !group_ok {
        log_error("OGPU: could not create the compute bind group");
        return false;
    }

    kernel.label = copy_string(options.label);
    kernel.group = group;
    kernel.max_workgroups = limits.maxComputeWorkgroupsPerDimension;
    kernel.alive = true;
    success = true;

    return true;
}

// Releases the pipeline, module and bind group. The interned layout stays with the cache.
destroy_compute_kernel :: (kernel: *Compute_Kernel) {
    if !kernel return;

    destroy_bind_group(*kernel.group);
    if kernel.pipeline wgpuComputePipelineRelease(kernel.pipeline);
    if kernel.module wgpuShaderModuleRelease(kernel.module);
    if kernel.label.count free(kernel.label);

    kernel.* = .{};
}

// Records this kernel into an already-open compute pass. Bounds lanes with `workgroups`; the shader
// itself returns early past the hit-slot count.
compute_kernel_dispatch :: (kernel: *Compute_Kernel, pass: WGPUComputePassEncoder,
                            workgroups: u32) -> bool {
    if !kernel.alive || !kernel.pipeline || !kernel.group.native_group || !pass {
        log_error("OGPU: compute dispatch needs a live kernel and pass");
        return false;
    }

    if workgroups == 0 return true;

    if workgroups > kernel.max_workgroups {
        log_error("OGPU: % compute workgroups exceed the % supported", workgroups,
                  kernel.max_workgroups);
        return false;
    }

    wgpuComputePassEncoderSetPipeline(pass, kernel.pipeline);
    wgpuComputePassEncoderSetBindGroup(pass, 0, kernel.group.native_group, 0, null);
    wgpuComputePassEncoderDispatchWorkgroups(pass, workgroups, 1, 1);
    kernel.dispatches += 1;
    kernel.last_workgroups = workgroups;

    return true;
}
