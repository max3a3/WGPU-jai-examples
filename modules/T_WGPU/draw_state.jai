// Prepared draw constructors and validation. Types are in `draw_state_types.jai`.

#import "Math";

// Associates an explicit bind group with its group index. The generated capture group's index is
// reserved by the pipeline.
withBindGroup :: (state: Draw_State, index: u32, group: BindGroup) -> Draw_State {
    result := state;
    pipeline := result.pipeline;

    if !pipeline.root || !root_record(pipeline.root, pipeline.pipeline_record, .RENDER_PIPELINE) {
        log_error("TypeGPU: withBindGroup needs a live pipeline");
        return .{};
    }

    if group.root != pipeline.root {
        log_error("TypeGPU: bind group % belongs to a different root", index);
        return .{};
    }

    if !root_record(pipeline.root, group.group_record, .BIND_GROUP) || !root_record(pipeline.root, group.layout_record, .BIND_GROUP_LAYOUT) {
        log_error("TypeGPU: bind group % has been released", index);
        return .{};
    }

    if pipeline.group_index != NO_GENERATED_GROUP && index == pipeline.group_index {
        log_error("TypeGPU: bind group % is reserved for the generated capture group", index);
        return .{};
    }

    if pipeline.reflected_group_count > 0 && !reflected_group_matches(pipeline, index, group) {
        log_error("TypeGPU: bind group % does not name its required reflected slot and layout", index);
        return .{};
    }

    for entry_index: 0..result.bind_group_count - 1 {
        existing := *result.bind_groups[entry_index];

        if existing.index == index {
            existing.group = group;
            return result;
        }
    }

    if result.bind_group_count >= MAX_DRAW_BIND_GROUPS {
        log_error("TypeGPU: at most % explicit bind groups are supported", MAX_DRAW_BIND_GROUPS);
        return .{};
    }

    result.bind_groups[result.bind_group_count] = .{ index = index, group = group };
    result.bind_group_count += 1;

    return result;
}

// A draw state for the common one-group pipeline. The group is bound at index 0 through
// `withBindGroup`, so root, liveness and generated-group checks are the same.
withPipelineGroup :: (pipeline: Bound_Render_Pipeline, group: BindGroup) -> Draw_State {
    state: Draw_State;
    state.pipeline = pipeline;

    return withBindGroup(state, 0, group);
}

// Selects the colour attachment for a draw. The returned target borrows its state and attachment.
withColorAttachment :: (state: Draw_State, attachment: Color_Attachment) -> Draw_Target {
    if !state.pipeline.root || !root_record(state.pipeline.root, state.pipeline.pipeline_record, .RENDER_PIPELINE) {
        log_error("TypeGPU: withColorAttachment needs a live draw state");
        return .{};
    }

    pipeline := state.pipeline;

    if pipeline.depth_only || pipeline.stencil_only {
        log_error("TypeGPU: a no-colour pipeline takes its own target, not a colour attachment");
        return .{};
    }

    if attachment.view && attachment.context {
        log_error("TypeGPU: an attachment names a view or a context, not both");
        return .{};
    }

    if attachment.context && (attachment.resolve_context || attachment.resolve_view) {
        log_error("TypeGPU: an attachment names one context target, not both a context and a resolve target");
        return .{};
    }

    if !attachment.view && !attachment.context {
        log_error("TypeGPU: an attachment needs a texture view or a canvas context");
        return .{};
    }

    if (attachment.resolve_view || attachment.resolve_context) && !attachment.view {
        log_error("TypeGPU: a resolve target needs the multisampled view to resolve from");
        return .{};
    }

    if attachment.resolve_view && attachment.resolve_context {
        log_error("TypeGPU: a resolve target names a view or a context, not both");
        return .{};
    }

    if attachment.view && attachment.format != .Undefined && attachment.format != pipeline.color_format {
        log_error("TypeGPU: the pipeline writes % but the attachment is %",
                  pipeline.color_format, attachment.format);
        return .{};
    }

    if attachment.context && !canvas_target_allowed(state, attachment.context) return .{};
    if attachment.resolve_context && !canvas_target_allowed(state, attachment.resolve_context) return .{};

    target: Draw_Target;
    target.state = state;
    target.attachment = attachment;

    return target;
}

// Adds the depth attachment a depth-tested pipeline needs. Load and store default to clearing and
// storing, so the first pass starts at `clear_value` (1 by default) and later passes use `.Load`.
withDepthAttachment :: (target: Draw_Target, depth: Depth_Attachment) -> Draw_Target {
    pipeline := target.state.pipeline;

    if !pipeline.root || !root_record(pipeline.root, pipeline.pipeline_record, .RENDER_PIPELINE) {
        log_error("TypeGPU: withDepthAttachment needs a live draw state");
        return .{};
    }

    if !pipeline.has_depth {
        log_error("TypeGPU: the pipeline has no depth state");
        return .{};
    }

    if !depth.view {
        log_error("TypeGPU: a depth attachment needs a texture view");
        return .{};
    }

    result := target;
    result.depth = depth;

    return result;
}

// Makes the target for a pass that writes depth only. The state's pipeline must be depth-only; the
// returned target has no colour attachment, so a batch records it before any colour pass.
withDepthOnlyTarget :: (state: Draw_State, depth: Depth_Attachment) -> Draw_Target {
    pipeline := state.pipeline;

    if !pipeline.root || !root_record(pipeline.root, pipeline.pipeline_record, .RENDER_PIPELINE) {
        log_error("TypeGPU: withDepthOnlyTarget needs a live draw state");
        return .{};
    }

    if !pipeline.depth_only {
        log_error("TypeGPU: withDepthOnlyTarget needs a depth-only pipeline");
        return .{};
    }

    if !pipeline.has_depth {
        log_error("TypeGPU: a depth-only pipeline needs depth state");
        return .{};
    }

    if !depth.view {
        log_error("TypeGPU: a depth-only target needs a depth attachment");
        return .{};
    }

    target: Draw_Target;
    target.state = state;
    target.depth = depth;

    return target;
}

#scope_module

// Validates the root and every record a prepared draw still needs. Public draw entry points call
// this before reading any native handle.
draw_state_live :: (state: Draw_State) -> bool {
    pipeline := state.pipeline;
    root := pipeline.root;

    if state.has_viewport && !draw_state_viewport_valid(state.viewport) return false;
    if state.has_stencil_reference && !state.pipeline.has_stencil return false;
    if !root || root.closed || !root_record(root, pipeline.pipeline_record, .RENDER_PIPELINE) return false;

    if pipeline.group_index != NO_GENERATED_GROUP && !bind_group_live(root, pipeline.group) return false;

    for index: 0..state.bind_group_count - 1 {
        group := state.bind_groups[index].group;

        if group.root != root || !bind_group_live(root, group) return false;
    }

    for index: 0..state.vertex_buffer_count - 1 {
        buffer := state.vertex_buffers[index].buffer;

        if buffer.root != root || !root_record(root, buffer.record, .BUFFER) return false;
    }

    if state.has_index_buffer {
        buffer := state.index_buffer.buffer;

        if buffer.root != root || !root_record(root, buffer.record, .BUFFER) return false;
    }

    if pipeline.reflected_group_count > 0 && !draw_state_reflected_groups_valid(state) return false;

    return true;
}

reflected_pipeline_group :: (pipeline: Bound_Render_Pipeline, index: u32) -> group: Reflected_Pipeline_Group, found: bool {
    for group_index: 0..pipeline.reflected_group_count - 1 {
        if pipeline.reflected_metadata.groups[group_index].index == index return pipeline.reflected_metadata.groups[group_index], true;
    }

    return;
}

reflected_group_matches :: (pipeline: Bound_Render_Pipeline, index: u32, group: BindGroup) -> bool {
    expected, found := reflected_pipeline_group(pipeline, index);
    return found && expected.binding_count > 0 &&
           group.layout_record == expected.layout_record && group.native_layout == expected.native_layout;
}

draw_state_reflected_groups_valid :: (state: Draw_State) -> bool {
    pipeline := state.pipeline;

    for group_index: 0..pipeline.reflected_group_count - 1 {
        expected := pipeline.reflected_metadata.groups[group_index];
        if expected.binding_count <= 0 continue;

        found := false;

        for index: 0..state.bind_group_count - 1 {
            bound := state.bind_groups[index];
            if bound.index != expected.index continue;

            if found {
                log_error("TypeGPU: draw binds reflected group % more than once", expected.index);
                return false;
            }

            if !reflected_group_matches(pipeline, bound.index, bound.group) {
                log_error("TypeGPU: draw group % does not match its reflected slot layout", expected.index);
                return false;
            }

            found = true;
        }

        if !found {
            log_error("TypeGPU: draw is missing required reflected group %", expected.index);
            return false;
        }
    }

    for index: 0..state.bind_group_count - 1 {
        bound := state.bind_groups[index];
        if !reflected_group_matches(pipeline, bound.index, bound.group) {
            log_error("TypeGPU: draw group % does not name its reflected pipeline slot", bound.index);
            return false;
        }
    }

    return true;
}

#scope_module

// Sets the pipeline, optional viewport, generated capture group, explicit groups and every vertex
// buffer on a pass. Pass-only state is applied here; the shared binding core is in
// `render_commands.jai` so a bundle encoder can record the same prepared state.
draw_state_set_pass_state :: (pass: WGPURenderPassEncoder, state: Draw_State) -> bool {
    if state.pipeline.has_stencil {
        wgpuRenderPassEncoderSetStencilReference(pass, state.stencil_reference);
    }

    if state.has_viewport {
        viewport := state.viewport;
        wgpuRenderPassEncoderSetViewport(pass, viewport.x, viewport.y, viewport.width, viewport.height,
                                         viewport.min_depth, viewport.max_depth);
    }

    recorder := Render_Recorder.{ pass = pass };

    return render_commands_bind_state(recorder, state);
}

#scope_module

// Native viewports require finite origins, positive finite dimensions and an ordered depth range
// inside [0, 1]. The same check guards manually assembled states at draw time.
draw_state_viewport_valid :: (viewport: Draw_Viewport) -> bool {
    if !is_finite(viewport.x) || !is_finite(viewport.y) ||
       !is_finite(viewport.width) || viewport.width <= 0.0 ||
       !is_finite(viewport.height) || viewport.height <= 0.0 ||
       !is_finite(viewport.min_depth) || viewport.min_depth < 0.0 || viewport.min_depth > 1.0 ||
       !is_finite(viewport.max_depth) || viewport.max_depth < 0.0 || viewport.max_depth > 1.0 ||
       viewport.min_depth > viewport.max_depth {
        log_error("TypeGPU: a viewport needs finite origins, positive finite dimensions and ordered depths in [0, 1]");
        return false;
    }

    return true;
}

#scope_file

// Shared checks for a context used directly or as a resolve target.
canvas_target_allowed :: (state: Draw_State, canvas: *Canvas_Context) -> bool {
    if canvas.root != state.pipeline.root {
        log_error("TypeGPU: the canvas context belongs to a different root");
        return false;
    }

    canvas_state := contextState(canvas);

    if !canvas_state {
        log_error("TypeGPU: the canvas context has been released");
        return false;
    }

    if canvas_state.device != state.pipeline.device {
        log_error("TypeGPU: the canvas context belongs to a different device");
        return false;
    }

    if canvas_state.needs_rebuild {
        log_error("TypeGPU: the canvas context changed format; rebuild the pipeline");
        return false;
    }

    if canvas_state.format != state.pipeline.color_format {
        log_error("TypeGPU: the pipeline writes % but the context presents %",
                  state.pipeline.color_format, canvas_state.format);
        return false;
    }

    return true;
}
