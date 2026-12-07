// Whole-collection binding for reflected render pipelines.
withBindGroups :: (state: Draw_State, groups: Reflected_Bind_Groups) -> Draw_State {
    pipeline := state.pipeline;

    if !pipeline.root || !root_record(pipeline.root, pipeline.pipeline_record, .RENDER_PIPELINE) {
        log_error("TypeGPU: withBindGroups needs a live reflected pipeline");
        return .{};
    }

    if pipeline.reflected_group_count <= 0 || groups.count < 0 ||
       groups.count > MAX_PIPELINE_BIND_GROUPS || groups.count > MAX_DRAW_BIND_GROUPS {
        log_error("TypeGPU: withBindGroups needs a complete reflected collection of at most % groups", MAX_PIPELINE_BIND_GROUPS);
        return .{};
    }

    candidate: Draw_State;
    candidate.pipeline = pipeline;
    candidate.bind_group_count = cast(s32) groups.count;

    for slot: 0..groups.count - 1 {
        candidate.bind_groups[slot] = .{ index = groups.indices[slot], group = groups.groups[slot] };
    }

    if !draw_state_live(candidate) {
        log_error("TypeGPU: withBindGroups needs a complete live collection for this reflected pipeline");
        return .{};
    }

    result := state;
    result.bind_groups = candidate.bind_groups;
    result.bind_group_count = candidate.bind_group_count;
    return result;
}
