// Frame descriptions and validation. Pass encoding and submission are in `draw_pass.jai`.

Draw_Outcome :: enum {
    Drawn;
    Skipped;
    Failed;
}

// One pass in a frame. `target` is complete (colour and depth attachments); the counts select the
// draw recorded in that pass. An indexed pass uses `index_count`, `first_index` and `base_vertex`
// and needs an index buffer on its draw state; a plain pass uses the vertex fields.
//
// `resolve_with_final` marks an intermediate colour pass in a final-only resolve chain: it writes
// an explicit multisampled view, names no resolve target, and is resolved by a later colour pass
// that writes the same view. The batch keeps the intermediate pass's view (instead of an acquired
// canvas frame) and validates that the chain ends on the same view.
Frame_Draw :: struct {
    target: Draw_Target;
    vertex_count: u32;
    instance_count: u32 = 1;
    first_vertex: u32 = 0;
    first_instance: u32 = 0;
    indexed := false;
    index_count: u32;
    first_index: u32;
    base_vertex: s32;
    resolve_with_final := false;
}

// One non-indexed pass.
frameDraw :: (target: Draw_Target, vertex_count: u32, instance_count: u32 = 1, first_vertex: u32 = 0, first_instance: u32 = 0) -> Frame_Draw {
    return .{
        target = target,
        vertex_count = vertex_count,
        instance_count = instance_count,
        first_vertex = first_vertex,
        first_instance = first_instance,
    };
}

// One indexed pass. The target's draw state must carry an index buffer.
frameDrawIndexed :: (target: Draw_Target, index_count: u32, instance_count: u32 = 1, first_index: u32 = 0, base_vertex: s32 = 0, first_instance: u32 = 0) -> Frame_Draw {
    return .{
        target = target,
        instance_count = instance_count,
        first_instance = first_instance,
        indexed = true,
        index_count = index_count,
        first_index = first_index,
        base_vertex = base_vertex,
    };
}

// Records, submits and (for a canvas) presents one draw. Equivalent to a one-pass `drawMany`.
draw :: (target: Draw_Target, vertex_count: u32, instance_count: u32 = 1, first_vertex: u32 = 0, first_instance: u32 = 0) -> Draw_Outcome {
    return drawMany(.[frameDraw(target, vertex_count, instance_count, first_vertex, first_instance)]);
}

// Records, submits and (for a canvas) presents one indexed draw. Equivalent to a one-pass
// `drawMany` of `frameDrawIndexed`.
drawIndexed :: (target: Draw_Target, index_count: u32, instance_count: u32 = 1, first_index: u32 = 0, base_vertex: s32 = 0, first_instance: u32 = 0) -> Draw_Outcome {
    return drawMany(.[frameDrawIndexed(target, index_count, instance_count, first_index, base_vertex, first_instance)]);
}

// Records several passes as one frame. All passes share one command encoder and one submit. With a
// canvas, the surface is acquired once, each colour pass writes into the multisampled view and
// resolves into that one acquired frame, and it is presented exactly once. The first pass usually
// clears and later passes load, which is how objects occlude each other across passes.
//
// A frame may start with depth-only passes (a shadow map, for example) followed by colour passes.
// Depth-only passes must come first and name only a depth attachment; the rest must name a colour
// target. A canvas frame's colour passes must all name the same context, directly or as their
// resolve context; offscreen colour passes cannot be mixed with canvas passes.
drawMany :: (draws: [] Frame_Draw) -> Draw_Outcome {
    if draws.count == 0 {
        log_error("TypeGPU: drawMany needs at least one pass");
        return .Failed;
    }

    frame_canvas: *Canvas_Context;
    has_canvas := false;
    has_offscreen := false;
    seen_colour := false;
    chain_view: WGPUTextureView;
    chain_count: s64;
    final_seen := false;

    for draw: draws {
        target := draw.target;

        if !draw_state_live(target.state) {
            log_error("TypeGPU: draw without a live target");
            return .Failed;
        }

        pipeline := target.state.pipeline;
        attachment := target.attachment;

        // A two-target pipeline needs a caller-managed pass; `Draw_Target` describes one colour
        // attachment, so the batch path cannot name the location-1 view.
        if pipeline.id_format != .Undefined {
            log_error("TypeGPU: drawMany cannot record a pipeline with a location-1 colour target; use a caller-managed pass");
            return .Failed;
        }

        if draw.indexed {
            if !draw_state_index_range(target.state, draw.index_count, draw.first_index) return .Failed;
        } else if draw.index_count != 0 {
            log_error("TypeGPU: a non-indexed pass names an index count; use frameDrawIndexed");
            return .Failed;
        }

        if pipeline.depth_only || pipeline.stencil_only {
            // Shadow- and mask-style passes form a prefix: every face is written before anything
            // samples it, and neither names a colour attachment of its own.
            if seen_colour {
                log_error("TypeGPU: a no-colour pass must precede the frame's colour passes");
                return .Failed;
            }

            if attachment.view || attachment.context || attachment.resolve_view || attachment.resolve_context {
                log_error("TypeGPU: a no-colour target cannot name a colour or resolve attachment");
                return .Failed;
            }
        } else {
            seen_colour = true;

            if draw.resolve_with_final {
                if final_seen {
                    log_error("TypeGPU: a resolve-with-final pass follows the chain's final pass");
                    return .Failed;
                }

                if !attachment.view || attachment.context || attachment.resolve_view || attachment.resolve_context {
                    log_error("TypeGPU: a resolve-with-final pass names one explicit colour view and no resolve target");
                    return .Failed;
                }

                if chain_count > 0 && attachment.view != chain_view {
                    log_error("TypeGPU: a resolve chain's intermediate passes name different colour views");
                    return .Failed;
                }

                chain_view = attachment.view;
                chain_count += 1;

                if !colour_target_attachments_valid(pipeline, target) return .Failed;

                // Intermediate passes join the colour passes but not the canvas/offscreen choice.
                if draw.indexed {
                    if !draw_state_index_range(target.state, draw.index_count, draw.first_index) return .Failed;
                } else if draw.index_count != 0 {
                    log_error("TypeGPU: a non-indexed pass names an index count; use frameDrawIndexed");
                    return .Failed;
                }

                continue;
            }

            if chain_count > 0 {
                if final_seen {
                    log_error("TypeGPU: a resolve chain has more than one final pass");
                    return .Failed;
                }

                if attachment.view != chain_view {
                    log_error("TypeGPU: the final resolve must write the chain's colour view");
                    return .Failed;
                }

                if !attachment.resolve_view && !attachment.resolve_context {
                    log_error("TypeGPU: the final pass of a resolve chain needs a resolve target");
                    return .Failed;
                }

                final_seen = true;
            }

            if attachment.context && attachment.view {
                log_error("TypeGPU: a draw attachment names a view and a context");
                return .Failed;
            }

            if attachment.resolve_context && !attachment.view {
                log_error("TypeGPU: a resolve context needs the multisampled view to resolve from");
                return .Failed;
            }

            canvas := attachment.context;
            if attachment.resolve_context canvas = attachment.resolve_context;

            if !attachment.view && !canvas {
                log_error("TypeGPU: a draw attachment needs a texture view or a canvas context");
                return .Failed;
            }

            if canvas {
                if has_canvas {
                    if frame_canvas != canvas {
                        log_error("TypeGPU: a frame's passes name different canvas contexts");
                        return .Failed;
                    }
                } else {
                    frame_canvas = canvas;
                    has_canvas = true;
                }
            } else {
                has_offscreen = true;
            }
        }

        if pipeline.depth_only {
            if !target.depth.view {
                log_error("TypeGPU: the pipeline has depth state but the target has no depth attachment");
                return .Failed;
            }

            if target.stencil.texture.native_view {
                log_error("TypeGPU: a depth-only target cannot name a stencil attachment");
                return .Failed;
            }
        } else if pipeline.stencil_only {
            if !draw_stencil_attachment_valid(pipeline, target.stencil) return .Failed;

            if target.depth.view {
                log_error("TypeGPU: a stencil-only target cannot name a depth attachment");
                return .Failed;
            }
        } else {
            if !colour_target_attachments_valid(pipeline, target) return .Failed;
        }
    }

    if chain_count > 0 && !final_seen {
        log_error("TypeGPU: a resolve-with-final pass needs a later colour pass that resolves it");
        return .Failed;
    }

    if has_canvas && has_offscreen {
        log_error("TypeGPU: a frame cannot mix canvas and offscreen passes");
        return .Failed;
    }

    if has_canvas return draw_frame_canvas(frame_canvas, draws);

    return draw_frame_offscreen(draws);
}

// The depth and stencil attachments a colour pass must pair with its pipeline.
colour_target_attachments_valid :: (pipeline: Bound_Render_Pipeline, target: Draw_Target) -> bool {
    if pipeline.has_depth && !target.depth.view {
        log_error("TypeGPU: the pipeline has depth state but the target has no depth attachment");
        return false;
    }

    if !pipeline.has_depth && target.depth.view {
        log_error("TypeGPU: the target has a depth attachment but the pipeline has no depth state");
        return false;
    }

    if pipeline.has_stencil {
        if !draw_stencil_attachment_valid(pipeline, target.stencil) return false;
    } else if target.stencil.texture.native_view {
        log_error("TypeGPU: the target has a stencil attachment but the pipeline has no stencil state");
        return false;
    }

    return true;
}
