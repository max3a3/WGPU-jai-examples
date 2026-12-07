// Guarded compute pipelines built from WGSL and a resource struct.
//
// `createGuardedComputePipeline(root, SOURCE, "update", resources)` scans the source for the
// resource fields it references, captures exactly those typed bindings, prepends their WGSL
// declarations, and appends a generated one-dimensional entry point. The entry runs 64-wide
// workgroups and returns when the invocation index reaches a private count uniform, so
// `dispatchThreads` can launch any logical thread count. Everything persistent is root-owned.

// One compute pipeline and the resources it needs to dispatch.
Guarded_Compute_Pipeline :: struct {
    root: *Root;
    record: s64 = -1;
    pipeline: WGPUComputePipeline;
    group: BindGroup;
    count: Buffer;
    device: WGPUDevice;
    queue: WGPUQueue;
}

// Specializes `SOURCE` for the resource fields it references and builds the pipeline. `ENTRY` names
// the WGSL function to wrap; it takes one `u32` invocation index. Captures are read from the live
// `resources` during creation only, so the returned pipeline never borrows the struct.
createGuardedComputePipeline :: (root: *Root, $SOURCE: string, $ENTRY: string, resources: *$T) -> pipeline: Guarded_Compute_Pipeline, success: bool {
    if !root_open(root) return .{}, false;

    start := root_checkpoint(root);

    captures: [..] Capture;
    defer array_free(captures);

    #insert -> string {
        builder: String_Builder;
        defer free_buffers(*builder);

        specialization, specialized := guarded_compute_specialization(SOURCE, ENTRY, T);

        defer {
            array_free(specialization.names);
            if specialization.entry_name.count free(specialization.entry_name);
            if specialization.count_name.count free(specialization.count_name);
            if specialization.error.count free(specialization.error);
        }

        if !specialized {
            print_to_builder(*builder, "entry_name := \"tgpu_guarded_entry\";\n");
            print_to_builder(*builder, "count_name := \"tgpu_invocation_count\";\n");
            print_to_builder(*builder, "log_error(\"%\");\n", jai_string_literal(specialization.error));
            print_to_builder(*builder, "return .{}, false;\n");
            return builder_to_string(*builder);
        }

        print_to_builder(*builder, "entry_name := \"%\";\n", specialization.entry_name);
        print_to_builder(*builder, "count_name := \"%\";\n", specialization.count_name);

        for name: specialization.names {
            print_to_builder(*builder, "if !guarded_capture_add(*captures, \"%\", resources.%) return .{}, false;\n", name, name);
        }

        return builder_to_string(*builder);
    }

    if !guarded_workgroup_supported(root.device) {
        return .{}, false;
    }

    count, count_ok := createUniform(root, u32, 0);

    if !count_ok {
        root_rollback(root, start);
        return .{}, false;
    }

    array_add(*captures, capture(count_name, count));

    bindings, resolved := resolveCaptures(.[], .[], captures);

    defer array_free(bindings);

    if !resolved {
        root_rollback(root, start);
        return .{}, false;
    }

    declarations := declarationsForStage(bindings, 0, .Compute);
    defer free(declarations);

    entry := guarded_entry_source(entry_name, count_name, ENTRY);
    defer free(entry);

    source := WGSL_String.join(declarations, "\n", SOURCE, "\n", entry);
    defer free(source);

    layouts: [..] Bind_Group_Layout;
    entries: [..] Entry;
    defer array_free(layouts);
    defer array_free(entries);

    for binding: bindings {
        array_add(*layouts, captureLayout(binding));
        array_add(*entries, captureEntry(binding));
    }

    group, group_ok := createBindGroup(root, layouts, entries);

    if !group_ok {
        root_rollback(root, start);
        return .{}, false;
    }

    native_layouts: [1] WGPUBindGroupLayout;
    native_layouts[0] = group.native_layout;
    native := compute_build_pipeline(root.device, source, entry_name, native_layouts);

    if !native {
        root_rollback(root, start);
        log_error("TypeGPU: could not create the guarded compute pipeline");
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
    pipeline.group = group;
    pipeline.count = count.buffer;
    pipeline.device = root.device;
    pipeline.queue = root.queue;

    return pipeline, true;
}

// Dispatches `threads` logical invocations. Zero is a successful no-op. The private count uniform is
// written first, so successive dispatches with different counts remain ordered on the queue.
dispatchThreads :: (pipeline: Guarded_Compute_Pipeline, threads: u32) -> bool {
    if !pipeline.root || pipeline.root.closed {
        log_error("TypeGPU: dispatchThreads on a destroyed root");
        return false;
    }

    root := pipeline.root;

    record := root_record(root, pipeline.record, .COMPUTE_PIPELINE);

    if !record || !record.payload {
        log_error("TypeGPU: dispatchThreads on a released compute pipeline");
        return false;
    }

    if !bind_group_live(root, pipeline.group) {
        log_error("TypeGPU: dispatchThreads on a released compute resource");
        return false;
    }

    group_record := root_record(root, pipeline.group.group_record, .BIND_GROUP);
    count_record := root_record(root, pipeline.count.record, .BUFFER);

    if !count_record || !count_record.payload {
        log_error("TypeGPU: dispatchThreads on a released count uniform");
        return false;
    }

    if threads == 0 return true;

    limit := root_compute_workgroup_limit(root);
    if limit == 0 return false;

    workgroups := (cast(u64) threads + GUARDED_WORKGROUP_SIZE - 1) / GUARDED_WORKGROUP_SIZE;

    if workgroups > cast(u64) limit {
        log_error("TypeGPU: % threads need % workgroups, more than the % supported", threads, workgroups, limit);
        return false;
    }

    wgpuQueueWriteBuffer(root.queue, cast(WGPUBuffer) count_record.payload, 0, *threads, 4);

    encoder := wgpuDeviceCreateCommandEncoder(root.device, null);

    if !encoder {
        log_error("TypeGPU: could not create a compute encoder");
        return false;
    }

    defer wgpuCommandEncoderRelease(encoder);

    pass_desc: WGPUComputePassDescriptor;
    pass := wgpuCommandEncoderBeginComputePass(encoder, *pass_desc);

    if !pass {
        log_error("TypeGPU: could not begin the compute pass");
        return false;
    }

    wgpuComputePassEncoderSetPipeline(pass, cast(WGPUComputePipeline) record.payload);
    wgpuComputePassEncoderSetBindGroup(pass, 0, cast(WGPUBindGroup) group_record.payload, 0, null);
    wgpuComputePassEncoderDispatchWorkgroups(pass, cast(u32) workgroups, 1, 1);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);

    commands := wgpuCommandEncoderFinish(encoder, null);

    if !commands {
        log_error("TypeGPU: could not finish the compute encoder");
        return false;
    }

    defer wgpuCommandBufferRelease(commands);

    wgpuQueueSubmit(root.queue, 1, *commands);

    return true;
}

// Releases the native pipeline and then its generated group and count uniform by consuming their
// root records. Copies observe the disposal; repeated release is safe.
release :: (pipeline: *Guarded_Compute_Pipeline) {
    if !pipeline.root return;

    root := pipeline.root;

    if !root.closed {
        root_consume(root, pipeline.record, .COMPUTE_PIPELINE);
        release(*pipeline.group);
        release(*pipeline.count);
    }

    pipeline.root = null;
    pipeline.record = -1;
    pipeline.pipeline = null;
    pipeline.count = .{};
    pipeline.device = null;
    pipeline.queue = null;
}

#scope_module

GUARDED_WORKGROUP_SIZE :: 64;

#scope_file

// Appends one resource capture to the generated list. Inputs that are not typed bindings are
// rejected here, after specialization has already reported the member.
guarded_capture_add :: (captures: *[..] Capture, name: string, value: $M/Mutable) -> bool {
    array_add(captures, capture(name, value));
    return true;
}

guarded_capture_add :: (captures: *[..] Capture, name: string, value: $U/Typed_Uniform) -> bool {
    array_add(captures, capture(name, value));
    return true;
}

guarded_capture_add :: (captures: *[..] Capture, name: string, value: $V) -> bool {
    log_error("TypeGPU: the compute resource '%' is not a mutable storage view or typed uniform", name);
    return false;
}

// The generated entry point around the named update function, with the invocation-count guard.
guarded_entry_source :: (entry_name, count_name, update_name: string) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    print_to_builder(*builder,
        "@compute @workgroup_size(%)\nfn %(@builtin(global_invocation_id) id: vec3u) {\n    if (id.x >= %) { return; }\n    %(id.x);\n}\n",
        GUARDED_WORKGROUP_SIZE, entry_name, count_name, update_name);

    return builder_to_string(*builder);
}

// Escapes text for a generated Jai string literal.
jai_string_literal :: (text: string) -> string {
    if text.count == 0 return "";

    builder: String_Builder;
    defer free_buffers(*builder);

    for *text {
        character := it.*;

        if character == #char "\"" || character == #char "\\" {
            append(*builder, "\\");
        } else if character == #char "\n" {
            append(*builder, "\\n");
            continue;
        }

        append(*builder, WGSL_String.slice(text, it_index, 1));
    }

    return builder_to_string(*builder);
}

guarded_workgroup_supported :: (device: WGPUDevice) -> bool {
    limits: WGPULimits;

    if wgpuDeviceGetLimits(device, *limits) != .Success {
        log_error("TypeGPU: could not query the device limits");
        return false;
    }

    if GUARDED_WORKGROUP_SIZE > limits.maxComputeWorkgroupSizeX || GUARDED_WORKGROUP_SIZE > limits.maxComputeInvocationsPerWorkgroup {
        log_error("TypeGPU: the device does not support %-thread workgroups", GUARDED_WORKGROUP_SIZE);
        return false;
    }

    return true;
}
