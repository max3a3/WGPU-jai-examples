// Explicit three-dimensional compute dispatch. A batch uses one encoder and one submit, with a
// separate compute pass for each step so ping-pong resources can change roles between passes.

// One prepared dispatch. The pipeline and group are borrowed; counts are workgroups, not invocations.
Compute_Dispatch :: struct {
    pipeline: Compute_Pipeline;
    group: BindGroup;
    workgroup_count_x: u32;
    workgroup_count_y: u32 = 1;
    workgroup_count_z: u32 = 1;
}

// Validates and copies one dispatch description. Validation is repeated at submission because a
// prepared value can outlive a release or be copied and modified.
prepareComputeDispatch :: (pipeline: Compute_Pipeline, group: BindGroup,
                           workgroup_count_x: u32, workgroup_count_y: u32 = 1,
                           workgroup_count_z: u32 = 1) -> dispatch: Compute_Dispatch, success: bool {
    dispatch = .{
        pipeline = pipeline,
        group = group,
        workgroup_count_x = workgroup_count_x,
        workgroup_count_y = workgroup_count_y,
        workgroup_count_z = workgroup_count_z,
    };

    if !compute_dispatch_resources_live(dispatch) return .{}, false;
    if compute_group_has_alias(group) return .{}, false;

    limit := root_compute_workgroup_limit(pipeline.root);
    if limit == 0 || !compute_workgroups_fit(dispatch, limit) return .{}, false;

    return dispatch, true;
}

// Submits one dispatch through the batch path.
dispatch :: (dispatch: Compute_Dispatch) -> bool {
    return dispatchMany(.[dispatch]);
}

// Submits one immediate dispatch with no retained description or extra preparation pass. The batch
// path validates the pipeline, group, aliases and limits once.
dispatchWorkgroups :: (pipeline: Compute_Pipeline, group: BindGroup,
                       workgroup_count_x: u32, workgroup_count_y: u32 = 1,
                       workgroup_count_z: u32 = 1) -> bool {
    return dispatchMany(.[Compute_Dispatch.{
        pipeline = pipeline,
        group = group,
        workgroup_count_x = workgroup_count_x,
        workgroup_count_y = workgroup_count_y,
        workgroup_count_z = workgroup_count_z,
    }]);
}

// Records one validated dispatch into an already-open compute pass. The caller owns pass
// begin/end, the encoder and submission, so a dispatch can join a render frame's command buffer.
dispatchToPass :: (pass: WGPUComputePassEncoder, dispatch: Compute_Dispatch) -> bool {
    if !pass {
        log_error("TypeGPU: dispatchToPass needs a live compute pass");
        return false;
    }

    root := dispatch.pipeline.root;

    if !root || root.closed {
        log_error("TypeGPU: dispatchToPass on a destroyed root");
        return false;
    }

    if !compute_dispatch_resources_live(dispatch) return false;
    if compute_group_has_alias(dispatch.group) return false;
    limit := root_compute_workgroup_limit(root);
    if limit == 0 || !compute_workgroups_fit(dispatch, limit) return false;

    return encode_compute_dispatch(pass, dispatch);
}

// Validates the whole batch before encoding, records each dispatch in its own pass, then submits one
// command buffer. A later invalid step therefore cannot leave an earlier step partially submitted.
dispatchMany :: (dispatches: [] Compute_Dispatch) -> bool {
    if dispatches.count == 0 {
        log_error("TypeGPU: dispatchMany needs at least one dispatch");
        return false;
    }

    root := dispatches[0].pipeline.root;

    if !root || root.closed {
        log_error("TypeGPU: dispatchMany on a destroyed root");
        return false;
    }

    limit := root_compute_workgroup_limit(root);
    if limit == 0 return false;

    for dispatch: dispatches {
        if dispatch.pipeline.root != root {
            log_error("TypeGPU: a compute batch's dispatches belong to different roots");
            return false;
        }

        if !compute_dispatch_resources_live(dispatch) return false;
        if compute_group_has_alias(dispatch.group) return false;
        if !compute_workgroups_fit(dispatch, limit) return false;
    }

    encoder := wgpuDeviceCreateCommandEncoder(root.device, null);

    if !encoder {
        log_error("TypeGPU: could not create a compute encoder");
        return false;
    }

    for dispatch: dispatches {
        pass_desc: WGPUComputePassDescriptor;
        pass := wgpuCommandEncoderBeginComputePass(encoder, *pass_desc);

        if !pass {
            wgpuCommandEncoderRelease(encoder);
            log_error("TypeGPU: could not begin a compute pass");
            return false;
        }

        if !encode_compute_dispatch(pass, dispatch) {
            wgpuComputePassEncoderEnd(pass);
            wgpuComputePassEncoderRelease(pass);
            wgpuCommandEncoderRelease(encoder);
            return false;
        }

        wgpuComputePassEncoderEnd(pass);
        wgpuComputePassEncoderRelease(pass);
    }

    commands := wgpuCommandEncoderFinish(encoder, null);
    wgpuCommandEncoderRelease(encoder);

    if !commands {
        log_error("TypeGPU: could not finish the compute encoder");
        return false;
    }

    wgpuQueueSubmit(root.queue, 1, *commands);
    wgpuCommandBufferRelease(commands);

    return true;
}

#scope_module

// Sets the pipeline, the explicit group and any generated capture group, then records the dispatch.
// Reruns no validation; the entry points above validate first.
encode_compute_dispatch :: (pass: WGPUComputePassEncoder, dispatch: Compute_Dispatch) -> bool {
    root := dispatch.pipeline.root;
    pipeline_record := root_record(root, dispatch.pipeline.record, .COMPUTE_PIPELINE);
    group_record := root_record(root, dispatch.group.group_record, .BIND_GROUP);

    if !pipeline_record || !pipeline_record.payload || !group_record || !group_record.payload {
        log_error("TypeGPU: compute dispatch on a released pipeline or group");
        return false;
    }

    wgpuComputePassEncoderSetPipeline(pass, cast(WGPUComputePipeline) pipeline_record.payload);
    wgpuComputePassEncoderSetBindGroup(pass, 0, cast(WGPUBindGroup) group_record.payload, 0, null);

    if dispatch.pipeline.group_index != NO_GENERATED_GROUP {
        generated_record := root_record(root, dispatch.pipeline.group.group_record, .BIND_GROUP);

        if !generated_record || !generated_record.payload {
            log_error("TypeGPU: compute dispatch on a released generated group");
            return false;
        }

        wgpuComputePassEncoderSetBindGroup(pass, dispatch.pipeline.group_index,
                                          cast(WGPUBindGroup) generated_record.payload, 0, null);
    }

    wgpuComputePassEncoderDispatchWorkgroups(pass, dispatch.workgroup_count_x,
                                             dispatch.workgroup_count_y, dispatch.workgroup_count_z);
    return true;
}

compute_dispatch_resources_live :: (dispatch: Compute_Dispatch) -> bool {
    pipeline := dispatch.pipeline;
    root := pipeline.root;

    if !root || root.closed || !root_record(root, pipeline.record, .COMPUTE_PIPELINE) {
        log_error("TypeGPU: compute dispatch on a released pipeline");
        return false;
    }

    if !root_record(root, pipeline.layout_record, .BIND_GROUP_LAYOUT) {
        log_error("TypeGPU: compute dispatch on a released shared layout");
        return false;
    }

    if pipeline.group_index != NO_GENERATED_GROUP && !bind_group_live(root, pipeline.group) {
        log_error("TypeGPU: compute dispatch on a released generated group or capture");
        return false;
    }

    if !bind_group_live(root, dispatch.group) {
        log_error("TypeGPU: compute dispatch on a released group or resource");
        return false;
    }

    if dispatch.group.layout_record != pipeline.layout_record {
        log_error("TypeGPU: compute dispatch group does not use the pipeline's shared layout");
        return false;
    }

    return !(pipeline.group_index != NO_GENERATED_GROUP &&
       !compute_groups_alias_free(dispatch.group, pipeline.group));
}

// A captured reader in the generated group must not alias a writable resource in the explicit
// group. Backing textures are compared by resource record, so different views still conflict.
compute_groups_alias_free :: (explicit, generated: BindGroup) -> bool {
    for index: 0..explicit.dependency_count - 1 {
        left := explicit.dependencies[index];

        for other: 0..generated.dependency_count - 1 {
            if !compute_dependencies_alias(left, generated.dependencies[other]) continue;

            log_error("TypeGPU: a capture group cannot read a resource the explicit group writes");
            return false;
        }
    }

    return true;
}

compute_workgroups_fit :: (dispatch: Compute_Dispatch, limit: u32) -> bool {
    if dispatch.workgroup_count_x > limit || dispatch.workgroup_count_y > limit ||
       dispatch.workgroup_count_z > limit {
        log_error("TypeGPU: compute dispatch % x % x % exceeds the device limit %",
                  dispatch.workgroup_count_x, dispatch.workgroup_count_y, dispatch.workgroup_count_z,
                  limit);
        return false;
    }

    return true;
}

// Resource identity, not view identity or binding slot, defines aliasing. This deliberately rejects
// even disjoint views of one texture until view ranges are recorded.
compute_group_has_alias :: (group: BindGroup) -> bool {
    for index: 0..group.dependency_count - 1 {
        left := group.dependencies[index];

        for other: index + 1..group.dependency_count - 1 {
            if !compute_dependencies_alias(left, group.dependencies[other]) continue;

            log_error("TypeGPU: a compute group cannot write the same resource twice or read and write it");
            return true;
        }
    }

    return false;
}

// True when both dependencies name the same resource and at least one of them writes it.
compute_dependencies_alias :: (left, right: Bind_Group_Dependency) -> bool {
    if left.root != right.root || left.record != right.record || left.kind != right.kind return false;

    return compute_dependency_write(left) || compute_dependency_write(right);
}

compute_dependency_write :: (dependency: Bind_Group_Dependency) -> bool {
    if dependency.kind == .TEXTURE return dependency.texture_write;
    if dependency.kind == .BUFFER return dependency.storage_write;
    return false;
}
