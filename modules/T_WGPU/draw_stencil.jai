// Stencil draw state and attachment constructors. The attachment type is in `draw_state_types.jai`;
// `draw_pass.jai` revalidates it before encoding.

// Selects the stencil reference value this draw sets. A stencil pipeline always sets one, so this
// only records a non-default value.
withStencilReference :: (state: Draw_State, reference: u32) -> Draw_State {
    if !state.pipeline.root || !root_record(state.pipeline.root, state.pipeline.pipeline_record, .RENDER_PIPELINE) {
        log_error("TypeGPU: withStencilReference needs a live draw state");
        return .{};
    }

    if !state.pipeline.has_stencil {
        log_error("TypeGPU: withStencilReference needs a stencil pipeline");
        return .{};
    }

    result := state;
    result.stencil_reference = reference;
    result.has_stencil_reference = true;

    return result;
}

// Adds the stencil attachment to a colour target. The pipeline must have stencil state.
withStencilAttachment :: (target: Draw_Target, stencil: Stencil_Attachment) -> Draw_Target {
    pipeline := target.state.pipeline;

    if !pipeline.root || !root_record(pipeline.root, pipeline.pipeline_record, .RENDER_PIPELINE) {
        log_error("TypeGPU: withStencilAttachment needs a live draw state");
        return .{};
    }

    if !pipeline.has_stencil {
        log_error("TypeGPU: the pipeline has no stencil state");
        return .{};
    }

    if !draw_stencil_attachment_valid(pipeline, stencil) return .{};

    result := target;
    result.stencil = stencil;

    return result;
}

// Makes the target for a pass that writes stencil only. The returned target has no colour
// attachment, so a batch records it before any colour pass.
withStencilOnlyTarget :: (state: Draw_State, stencil: Stencil_Attachment) -> Draw_Target {
    pipeline := state.pipeline;

    if !pipeline.root || !root_record(pipeline.root, pipeline.pipeline_record, .RENDER_PIPELINE) {
        log_error("TypeGPU: withStencilOnlyTarget needs a live draw state");
        return .{};
    }

    if !pipeline.stencil_only {
        log_error("TypeGPU: withStencilOnlyTarget needs a stencil-only pipeline");
        return .{};
    }

    if !draw_stencil_attachment_valid(pipeline, stencil) return .{};

    target: Draw_Target;
    target.state = state;
    target.stencil = stencil;

    return target;
}

// Checks the attachment fits the pipeline and is still live. Used when a target is built and again
// before submission, so a target prepared before a resize cannot submit a released texture or view.
draw_stencil_attachment_valid :: (pipeline: Bound_Render_Pipeline, stencil: Stencil_Attachment) -> bool {
    texture := stencil.texture;

    if !texture.root {
        log_error("TypeGPU: the pipeline needs a stencil attachment");
        return false;
    }

    if texture.root != pipeline.root {
        log_error("TypeGPU: a stencil attachment belongs to a different root");
        return false;
    }

    if !root_record(texture.root, texture.record, .TEXTURE) || !root_record(texture.root, texture.view_record, .TEXTURE_VIEW) {
        log_error("TypeGPU: the stencil attachment has been released");
        return false;
    }

    if !(texture.usage & .RenderAttachment) {
        log_error("TypeGPU: the stencil texture was not created with render attachment usage");
        return false;
    }

    if texture.format != .Stencil8 {
        log_error("TypeGPU: a stencil attachment needs a .Stencil8 texture, got %", texture.format);
        return false;
    }

    if texture.sample_count != pipeline.sample_count {
        log_error("TypeGPU: the stencil texture has % samples but the pipeline was built for %",
                  texture.sample_count, pipeline.sample_count);
        return false;
    }

    if stencil.load_op != .Load && stencil.load_op != .Clear {
        log_error("TypeGPU: a stencil attachment load operation is Load or Clear");
        return false;
    }

    if stencil.store_op != .Store && stencil.store_op != .Discard {
        log_error("TypeGPU: a stencil attachment store operation is Store or Discard");
        return false;
    }

    if stencil.clear_value > 0xFF {
        log_error("TypeGPU: a stencil clear value of % does not fit 8 bits", stencil.clear_value);
        return false;
    }

    return true;
}
