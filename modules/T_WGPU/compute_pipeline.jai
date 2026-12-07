// Explicit compute pipelines with a static entry point, one shared bind group layout and optional
// pipeline-owned uniform captures in generated group 1.

// One root-owned native compute pipeline. The shared layout and dispatch groups are application-owned;
// `group` is owned only when this pipeline generated it from uniform captures.
Compute_Pipeline :: struct {
    root: *Root;
    record: s64 = -1;
    pipeline: WGPUComputePipeline;
    layout_record: s64 = -1;
    group: BindGroup;
    group_index: u32 = NO_GENERATED_GROUP;
    device: WGPUDevice;
}

// Decorates `source` with the compute-visible shared-layout declarations and builds `entry_point`.
// The default entry is `main`; unlike guarded compute, this path adds no invocation guard.
createComputePipeline :: (root: *Root, source: string, shared_layout: *Shared_Bind_Group_Layout,
                           entry_point := "main") -> pipeline: Compute_Pipeline, success: bool {
    return create_explicit_compute_pipeline(root, source, shared_layout, .[], entry_point);
}

// Builds an explicit compute pipeline with shared group 0 and a generated group 1 for uniform captures.
// Storage captures are rejected; writable storage remains available through guarded compute.
createComputePipeline :: (root: *Root, source: string, shared_layout: *Shared_Bind_Group_Layout,
                           uniforms: [] Capture, entry_point := "main") -> pipeline: Compute_Pipeline, success: bool {
    return create_explicit_compute_pipeline(root, source, shared_layout, uniforms, entry_point);
}

// Builds an explicit compute pipeline whose captures are inferred from the typed-uniform members
// `resources` names in the composed source. The record is read during creation only.
createComputePipeline :: (root: *Root, source: string, shared_layout: *Shared_Bind_Group_Layout,
                           resources: *$R, entry_point := "main") -> pipeline: Compute_Pipeline, success: bool {
    inferred: [..] Capture;
    defer array_free(inferred);

    inferred, success = captureResources(source, entry_point, stageResources(resources), shared_layout, .Compute);

    if !success return .{}, false;

    return create_explicit_compute_pipeline(root, source, shared_layout, inferred, entry_point);
}

// Releases the native pipeline and then its generated bind group. The shared layout, explicit dispatch
// groups and captured uniform buffers remain application-owned.
release :: (pipeline: *Compute_Pipeline) {
    if !pipeline.root return;

    root := pipeline.root;

    if !root.closed root_consume(root, pipeline.record, .COMPUTE_PIPELINE);
    release(*pipeline.group);

    pipeline.root = null;
    pipeline.record = -1;
    pipeline.pipeline = null;
    pipeline.layout_record = -1;
    pipeline.group = .{};
    pipeline.group_index = NO_GENERATED_GROUP;
    pipeline.device = null;
}

#scope_file

create_explicit_compute_pipeline :: (root: *Root, source: string, shared_layout: *Shared_Bind_Group_Layout,
                                     captures: [] Capture, entry_point: string) -> pipeline: Compute_Pipeline, success: bool {
    if !root_open(root) return .{}, false;
    if !source.count {
        log_error("TypeGPU: createComputePipeline needs WGSL source");
        return .{}, false;
    }
    if !valid_wgsl_name(entry_point) {
        log_error("TypeGPU: '%' is not a usable compute entry point", entry_point);
        return .{}, false;
    }

    scan, scanned := scan_wgsl_source(source, entry_point);
    defer {
        array_free(scan.free_names);
        array_free(scan.identifiers);
        array_free(scan.functions);
        if scan.error.count free(scan.error);
    }
    if !scanned {
        log_error("%", scan.error);
        return .{}, false;
    }

    if !shared_layout {
        log_error("TypeGPU: createComputePipeline needs a shared bind group layout");
        return .{}, false;
    }
    if shared_layout.root != root {
        log_error("TypeGPU: the compute shared layout belongs to a different root");
        return .{}, false;
    }

    layout_record := root_record(root, shared_layout.record, .BIND_GROUP_LAYOUT);
    if !layout_record || !layout_record.payload || !shared_layout.native_layout {
        log_error("TypeGPU: createComputePipeline on a released shared layout");
        return .{}, false;
    }

    start := root_checkpoint(root);
    bindings, resolved := resolveCaptures(.[], .[], captures);
    defer array_free(bindings);

    if !resolved {
        root_rollback(root, start);
        return .{}, false;
    }

    for binding: bindings {
        if binding.kind == .STORAGE_READ_WRITE {
            root_rollback(root, start);
            log_error("TypeGPU: writable storage captures belong to guarded compute");
            return .{}, false;
        }
    }

    if !captureSharedLayoutsValid(bindings, shared_layout) {
        root_rollback(root, start);
        return .{}, false;
    }

    decorated := decorate_source(source, "", bindings, 1, .Compute, shared_layout);
    defer free(decorated);

    if bindings.count > 0 {
        layouts: [..] Bind_Group_Layout;
        entries: [..] Entry;
        defer array_free(layouts);
        defer array_free(entries);

        for binding: bindings {
            array_add(*layouts, captureLayout(binding));
            array_add(*entries, captureEntry(binding));
        }

        pipeline.group, success = createBindGroup(root, layouts, entries);
        if !success {
            root_rollback(root, start);
            return .{}, false;
        }

        pipeline.group_index = 1;
    }

    combined: [..] WGPUBindGroupLayout;
    defer array_free(combined);
    array_add(*combined, shared_layout.native_layout);
    if bindings.count > 0 array_add(*combined, pipeline.group.native_layout);

    native := compute_build_pipeline(root.device, decorated, entry_point, combined);
    if !native {
        root_rollback(root, start);
        log_error("TypeGPU: could not create the compute pipeline");
        return .{}, false;
    }

    record, registered := register_compute_pipeline(root, native);
    if !registered {
        root_rollback(root, start);
        return .{}, false;
    }

    pipeline.root = root;
    pipeline.record = record;
    pipeline.pipeline = native;
    pipeline.layout_record = shared_layout.record;
    pipeline.device = root.device;

    return pipeline, true;
}

#scope_module

compute_build_pipeline :: (device: WGPUDevice, source: string, entry: string,
                            group_layouts: [] WGPUBindGroupLayout) -> WGPUComputePipeline {
    wgsl: WGPUShaderSourceWGSL;
    wgsl.code = to_string_view(source);

    module_desc: WGPUShaderModuleDescriptor;
    module_desc.label = to_string_view("TypeGPU compute");
    module_desc.nextInChain = *wgsl.chain;

    module := wgpuDeviceCreateShaderModule(device, *module_desc);
    if !module return null;
    defer wgpuShaderModuleRelease(module);

    layout_desc: WGPUPipelineLayoutDescriptor;
    layout_desc.bindGroupLayoutCount = cast(u64) group_layouts.count;
    layout_desc.bindGroupLayouts = group_layouts.data;
    layout := wgpuDeviceCreatePipelineLayout(device, *layout_desc);
    if !layout return null;
    defer wgpuPipelineLayoutRelease(layout);

    desc: WGPUComputePipelineDescriptor;
    desc.label = to_string_view("TypeGPU compute");
    desc.layout = layout;
    desc.compute.module = module;
    desc.compute.entryPoint = to_string_view(entry);

    return wgpuDeviceCreateComputePipeline(device, *desc);
}

register_compute_pipeline :: (root: *Root, native: WGPUComputePipeline) -> record: s64, success: bool {
    if !native return -1, false;

    index, reserved := root_reserve(root, .COMPUTE_PIPELINE, compute_pipeline_cleanup);
    if !reserved {
        wgpuComputePipelineRelease(native);
        return -1, false;
    }

    root_publish(root, index, cast(*void) native);
    return index, true;
}

compute_pipeline_cleanup :: (record: *Resource_Record) {
    if record.payload wgpuComputePipelineRelease(cast(WGPUComputePipeline) record.payload);
}
