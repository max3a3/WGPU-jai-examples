// Pass encoding and frame submission: one command encoder, one submit and, for a canvas, one
// acquire and one present. `drawMany` in `draw.jai` validates the frame before calling here.
//
// A depth-only pass begins a render pass with no colour attachment; its pipeline's fragment stage
// writes `@builtin(frag_depth)` into the depth attachment. Colour passes keep the existing path.

#scope_module

// One pass's descriptor and draw, recorded into a caller-managed encoder.
encode_pass :: (encoder: WGPUCommandEncoder, state: Draw_State, attachment: Color_Attachment,
                view: WGPUTextureView, resolve_view: WGPUTextureView, depth: Depth_Attachment,
                stencil: Stencil_Attachment, draw: Frame_Draw) -> bool {
    color: WGPURenderPassColorAttachment;
    color.view = view;
    color.resolveTarget = resolve_view;
    color.loadOp = attachment.load_op;
    color.storeOp = attachment.store_op;
    color.clearValue = attachment.clear_value;

    pass_desc: WGPURenderPassDescriptor;

    if !state.pipeline.depth_only && !state.pipeline.stencil_only {
        pass_desc.colorAttachmentCount = 1;
        pass_desc.colorAttachments = *color;
    }

    depth_desc: WGPURenderPassDepthStencilAttachment;

    // A depth format writes the depth aspect; `.Stencil8` writes only the stencil one. The
    // operations that do not apply stay Undefined.
    if depth.view || stencil.texture.native_view {
        depth_desc.view = depth.view;
        if !depth_desc.view depth_desc.view = stencil.texture.native_view;
    }

    if depth.view {
        depth_desc.depthLoadOp = depth.load_op;
        depth_desc.depthStoreOp = depth.store_op;
        depth_desc.depthClearValue = depth.clear_value;
    }

    if stencil.texture.native_view {
        depth_desc.stencilLoadOp = stencil.load_op;
        depth_desc.stencilStoreOp = stencil.store_op;
        depth_desc.stencilClearValue = stencil.clear_value;
    }

    if depth_desc.view pass_desc.depthStencilAttachment = *depth_desc;

    pass := wgpuCommandEncoderBeginRenderPass(encoder, *pass_desc);

    if !pass {
        log_error("TypeGPU: could not begin the render pass");
        return false;
    }

    recorded := false;

    if draw.indexed {
        recorded = drawIndexedToPass(pass, state, draw.index_count, draw.instance_count,
                                     draw.first_index, draw.base_vertex, draw.first_instance);
    } else {
        recorded = drawToPass(pass, state, draw.vertex_count, draw.instance_count, draw.first_vertex,
                              draw.first_instance);
    }

    if !recorded {
        wgpuRenderPassEncoderEnd(pass);
        wgpuRenderPassEncoderRelease(pass);
        return false;
    }

    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    return true;
}

// Creates one encoder, records every pass, finishes and submits it. Every pass must belong to
// `root`; a canvas view resolves the colour passes into the acquired frame.
submit_frame :: (root: *Root, draws: [] Frame_Draw, frame_view: WGPUTextureView) -> bool {
    encoder := wgpuDeviceCreateCommandEncoder(root.device, null);

    if !encoder {
        log_error("TypeGPU: could not create a command encoder");
        return false;
    }

    for draw: draws {
        target := draw.target;
        attachment := target.attachment;
        color_view := attachment.view;
        resolve_view := attachment.resolve_view;

        if target.state.pipeline.root != root {
            wgpuCommandEncoderRelease(encoder);
            log_error("TypeGPU: a frame's passes belong to different roots");
            return false;
        }

        // A target may have been prepared before a resize released its stencil texture.
        if target.state.pipeline.has_stencil && !draw_stencil_attachment_valid(target.state.pipeline, target.stencil) {
            wgpuCommandEncoderRelease(encoder);
            return false;
        }

        if target.state.pipeline.depth_only || target.state.pipeline.stencil_only {
            if !encode_pass(encoder, target.state, attachment, null, null, target.depth, target.stencil, draw) {
                wgpuCommandEncoderRelease(encoder);
                return false;
            }

            continue;
        }

        if frame_view && !draw.resolve_with_final {
            color_view = frame_view;
            resolve_view = null;

            if attachment.resolve_context {
                color_view = attachment.view;
                resolve_view = frame_view;
            }
        }

        if !encode_pass(encoder, target.state, attachment, color_view, resolve_view, target.depth,
                        target.stencil, draw) {
            wgpuCommandEncoderRelease(encoder);
            return false;
        }
    }

    commands := wgpuCommandEncoderFinish(encoder, null);
    wgpuCommandEncoderRelease(encoder);

    if !commands {
        log_error("TypeGPU: could not finish the command encoder");
        return false;
    }

    wgpuQueueSubmit(root.queue, 1, *commands);
    wgpuCommandBufferRelease(commands);

    return true;
}

// All passes in one submit, no presentation.
draw_frame_offscreen :: (draws: [] Frame_Draw) -> Draw_Outcome {
    root := draws[0].target.state.pipeline.root;

    if !root || root.closed {
        log_error("TypeGPU: submit on a destroyed root");
        return .Failed;
    }

    if !submit_frame(root, draws, null) return .Failed;

    return .Drawn;
}

// The canvas entry acquires once and calls this submitter synchronously with the drawable view.
Canvas_Frame_Submission :: struct {
    root: *Root;
    draws: [] Frame_Draw;
}

canvas_submit_draws :: (view: WGPUTextureView, userdata: *void) -> bool {
    submission := cast(*Canvas_Frame_Submission) userdata;
    return submit_frame(submission.root, submission.draws, view);
}

// Acquires the canvas once, records every pass into that frame and presents once.
draw_frame_canvas :: (canvas: *Canvas_Context, draws: [] Frame_Draw) -> Draw_Outcome {
    root := draws[0].target.state.pipeline.root;

    if !root || root.closed {
        log_error("TypeGPU: draw on a destroyed root");
        return .Failed;
    }

    canvas_state := contextState(canvas);

    if !canvas_state {
        log_error("TypeGPU: the canvas context has been released");
        return .Failed;
    }

    for draw: draws {
        pipeline := draw.target.state.pipeline;

        if canvas.root != root || pipeline.root != root {
            log_error("TypeGPU: a frame's pass and canvas belong to different roots");
            return .Failed;
        }

        if canvas_state.device != pipeline.device {
            log_error("TypeGPU: the canvas context belongs to a different device");
            return .Failed;
        }

        // A depth-only or stencil-only prefix writes no colour, so the canvas format does not
        // constrain it. An intermediate resolve-chain pass writes its own MSAA view; the final pass
        // carries the canvas association and is checked here.
        if pipeline.depth_only || pipeline.stencil_only continue;
        if draw.resolve_with_final continue;

        if canvas_state.needs_rebuild {
            log_error("TypeGPU: the canvas context changed format; rebuild the pipeline");
            return .Failed;
        }

        if canvas_state.format != pipeline.color_format {
            log_error("TypeGPU: the pipeline writes % but the context presents %",
                      pipeline.color_format, canvas_state.format);
            return .Failed;
        }
    }

    submission := Canvas_Frame_Submission.{ root, draws };
    status := canvasDrawFrame(canvas, canvas_submit_draws, *submission);

    if status == .DRAWN return .Drawn;
    if status == .SKIPPED return .Skipped;
    return .Failed;
}
