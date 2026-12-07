// A prepared draw state recorded into an open render pass or a render bundle encoder.
//
// `recorderBindState` validates the live pipeline, groups, index buffer and vertex buffers once,
// then binds them on the chosen destination. A recorder accepts one prepared state per recording;
// a bundle recorder also requires that state to belong to the encoder's root and to match its
// color/depth/sample signature. Pass-only state (stencil reference, viewport, scissor, load/store)
// is applied by `draw_state_set_pass_state`; a bundle cannot record it.
//
// `recorderDrawRange` validates once and emits a run of draws whose first instance advances, which
// is the repeated-cube case. `recorderDraw` stays checked for arbitrary callers.
//
// ```jai
// recorder := tgpu.recorderForPass(pass);
// if tgpu.recorderBindState(*recorder, state) {
//     tgpu.recorderDrawRange(*recorder, 36, cast(u32) count);
// }
// ```

Render_Recorder :: struct {
    // The bundle encoder's root; null for a pass recorder.
    root: *Root;
    pass: WGPURenderPassEncoder;
    bundle: WGPURenderBundleEncoder;
    // The bundle encoder's declared pass signature; unset for a pass recorder.
    color_format: WGPUTextureFormat = .Undefined;
    depth_format: WGPUTextureFormat = .Undefined;
    sample_count: u32 = 1;
    // The one prepared state the recording references, revalidated before replay.
    state: Draw_State;
    state_bound := false;
    draw_count: u64;
}

recorderForPass :: (pass: WGPURenderPassEncoder) -> Render_Recorder {
    recorder: Render_Recorder;
    recorder.pass = pass;
    return recorder;
}

// Binds the pipeline, explicit groups, index buffer and vertex buffers for one prepared state.
// Only one state may be bound per recording: a second state is rejected rather than silently
// replacing the dependency snapshot.
recorderBindState :: (recorder: *Render_Recorder, state: Draw_State) -> bool {
    if !recorder return false;

    if recorder.state_bound {
        log_error("TypeGPU: a recorder accepts one prepared state per recording");
        return false;
    }

    if !render_commands_bind_state(recorder.*, state) return false;

    recorder.state = state;
    recorder.state_bound = true;

    return true;
}

recorderDraw :: (recorder: *Render_Recorder, vertex_count: u32, instance_count: u32 = 1,
                 first_vertex: u32 = 0, first_instance: u32 = 0) -> bool {
    if !recorder || !recorder.state_bound {
        log_error("TypeGPU: a draw needs a recorder bound to a live state");
        return false;
    }

    if !draw_state_live(recorder.state) {
        log_error("TypeGPU: the recorder's prepared state is no longer live");
        return false;
    }

    if recorder.pass {
        wgpuRenderPassEncoderDraw(recorder.pass, vertex_count, instance_count, first_vertex,
                                  first_instance);
    } else {
        wgpuRenderBundleEncoderDraw(recorder.bundle, vertex_count, instance_count, first_vertex,
                                    first_instance);
    }

    recorder.draw_count += 1;

    return true;
}

recorderDrawIndexed :: (recorder: *Render_Recorder, index_count: u32, instance_count: u32 = 1,
                        first_index: u32 = 0, base_vertex: s32 = 0, first_instance: u32 = 0) -> bool {
    if !recorder || !recorder.state_bound {
        log_error("TypeGPU: a draw needs a recorder bound to a live state");
        return false;
    }

    if !draw_state_live(recorder.state) {
        log_error("TypeGPU: the recorder's prepared state is no longer live");
        return false;
    }

    if !draw_state_index_range(recorder.state, index_count, first_index) return false;

    if recorder.pass {
        wgpuRenderPassEncoderDrawIndexed(recorder.pass, index_count, instance_count, first_index,
                                         base_vertex, first_instance);
    } else {
        wgpuRenderBundleEncoderDrawIndexed(recorder.bundle, index_count, instance_count,
                                           first_index, base_vertex, first_instance);
    }

    recorder.draw_count += 1;

    return true;
}

// Records `count` non-indexed draws, advancing `first_instance` from `first_instance` by one per
// draw. Validates the bound state once, so a long immutable run does not repeat liveness checks.
recorderDrawRange :: (recorder: *Render_Recorder, vertex_count: u32, count: u32,
                      instance_count: u32 = 1, first_vertex: u32 = 0,
                      first_instance: u32 = 0) -> bool {
    if !recorder || !recorder.state_bound {
        log_error("TypeGPU: a draw range needs a recorder bound to a live state");
        return false;
    }

    if !draw_state_live(recorder.state) {
        log_error("TypeGPU: the recorder's prepared state is no longer live");
        return false;
    }

    for i: 0..cast(s64) count - 1 {
        instance := first_instance + cast(u32) i;

        if recorder.pass {
            wgpuRenderPassEncoderDraw(recorder.pass, vertex_count, instance_count, first_vertex,
                                      instance);
        } else {
            wgpuRenderBundleEncoderDraw(recorder.bundle, vertex_count, instance_count,
                                        first_vertex, instance);
        }
    }

    recorder.draw_count += count;

    return true;
}

#scope_module

// Shared binding: liveness, then pipeline, groups, index buffer and vertex buffers on the
// destination.
render_commands_bind_state :: (recorder: Render_Recorder, state: Draw_State) -> bool {
    if !recorder.pass && !recorder.bundle {
        log_error("TypeGPU: render commands need a render pass or a bundle encoder");
        return false;
    }

    if !draw_state_live(state) {
        log_error("TypeGPU: a recorder needs a live prepared state");
        return false;
    }

    pipeline := state.pipeline;
    root := pipeline.root;

    if recorder.bundle {
        if !recorder.root || root != recorder.root {
            log_error("TypeGPU: a render bundle can only record state from its own root");
            return false;
        }

        if pipeline.color_format != recorder.color_format ||
           pipeline.depth_format != recorder.depth_format ||
           pipeline.sample_count != recorder.sample_count {
            log_error("TypeGPU: the pipeline signature does not match the bundle encoder");
            return false;
        }

        if state.has_viewport || state.has_stencil_reference {
            log_error("TypeGPU: a render bundle cannot record viewport or stencil reference");
            return false;
        }
    }

    if recorder.pass {
        // The pass helper also binds the generated capture group.
        setPipeline(recorder.pass, pipeline);
    } else {
        if pipeline.group_index != NO_GENERATED_GROUP && !bind_group_live(root, pipeline.group) {
            log_error("TypeGPU: a bundle recording uses a released generated group");
            return false;
        }

        wgpuRenderBundleEncoderSetPipeline(recorder.bundle, pipeline.pipeline);

        if pipeline.group_index != NO_GENERATED_GROUP {
            group_record := root_record(root, pipeline.group.group_record, .BIND_GROUP);

            if !group_record || !group_record.payload {
                log_error("TypeGPU: a bundle recording uses a released generated group");
                return false;
            }

            wgpuRenderBundleEncoderSetBindGroup(recorder.bundle, pipeline.group_index,
                                                cast(WGPUBindGroup) group_record.payload, 0, null);
        }
    }

    for index: 0..state.bind_group_count - 1 {
        binding := state.bind_groups[index];

        if pipeline.group_index != NO_GENERATED_GROUP && binding.index == pipeline.group_index {
            log_error("TypeGPU: an explicit bind group uses the generated group index");
            return false;
        }

        record := root_record(root, binding.group.group_record, .BIND_GROUP);

        if !record || !record.payload {
            log_error("TypeGPU: an explicit bind group has been released");
            return false;
        }

        if binding.group.layout_record >= 0 && !root_record(root, binding.group.layout_record, .BIND_GROUP_LAYOUT) {
            log_error("TypeGPU: an explicit bind group's layout has been released");
            return false;
        }

        native_group := cast(WGPUBindGroup) record.payload;

        if recorder.pass wgpuRenderPassEncoderSetBindGroup(recorder.pass, binding.index, native_group, 0, null);
        else wgpuRenderBundleEncoderSetBindGroup(recorder.bundle, binding.index, native_group, 0, null);
    }

    if state.has_index_buffer {
        index := state.index_buffer;
        record := root_record(root, index.buffer.record, .BUFFER);

        if !record || !record.payload {
            log_error("TypeGPU: the index buffer has been released");
            return false;
        }

        if !(index.buffer.usage & .Index) {
            log_error("TypeGPU: the index buffer was not created with index usage");
            return false;
        }

        native_index := cast(WGPUBuffer) record.payload;

        if recorder.pass wgpuRenderPassEncoderSetIndexBuffer(recorder.pass, native_index, index.format,
                                                              index.offset, index.size);
        else wgpuRenderBundleEncoderSetIndexBuffer(recorder.bundle, native_index, index.format,
                                                   index.offset, index.size);
    }

    for index: 0..state.vertex_buffer_count - 1 {
        vertex_buffer := state.vertex_buffers[index];
        record := root_record(root, vertex_buffer.buffer.record, .BUFFER);

        if !record || !record.payload {
            log_error("TypeGPU: a vertex buffer has been released");
            return false;
        }

        native_buffer := cast(WGPUBuffer) record.payload;

        if recorder.pass wgpuRenderPassEncoderSetVertexBuffer(recorder.pass, vertex_buffer.slot,
                                                               native_buffer, vertex_buffer.offset,
                                                               vertex_buffer.size);
        else wgpuRenderBundleEncoderSetVertexBuffer(recorder.bundle, vertex_buffer.slot,
                                                    native_buffer, vertex_buffer.offset,
                                                    vertex_buffer.size);
    }

    return true;
}
