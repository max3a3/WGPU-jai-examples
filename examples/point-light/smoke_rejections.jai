// Format-rebuild reuse checks and validation rejections for the point-light smoke. Loaded by
// `smoke.jai` after the scene, support and fixture files.
#import "Basic";
#import "Extensions/WebGPU";

// Rebuilds the two colour pipelines for another surface format and then back, checking that every
// other scene resource (the shadow pipeline, cube, views, sampler, geometry, layouts and groups)
// is reused. The frame is not redrawn here.
smoke_pipeline_rebuild :: (root: *tgpu.Root, scene: *Point_Light_Scene, checks: *s64, failures: *s64) {
    shadow_pipeline := scene.shadow_pipeline.pipeline;
    mesh_record := scene.mesh.record;
    texture_record := scene.shadow_texture.record;
    cube_record := scene.shadow_cube_view.record;
    sampler_record := scene.shadow_sampler.record;
    scene_layout_record := scene.scene_layout.record;
    group_record := scene.scene_group.group_record;

    #if tgpu.LEDGER_DEBUG {
        before := tgpu.rootLiveCount(root);
    }

    tgpu.release(*scene.scene_pipeline);
    tgpu.release(*scene.marker_pipeline);
    scene.format = .BGRA8Unorm;

    scene_pipeline, marker_pipeline, rebuilt := create_point_light_color_pipelines(root, scene);

    check(checks, failures, rebuilt && scene_pipeline.color_format == .BGRA8Unorm &&
                             marker_pipeline.color_format == .BGRA8Unorm,
          "the format-rebuild pipelines were not created for BGRA8Unorm");

    if rebuilt {
        scene.scene_pipeline = scene_pipeline;
        scene.marker_pipeline = marker_pipeline;

        check(checks, failures, use_point_light_pipelines(scene),
              "the format rebuild could not rebind the colour states");
        check(checks, failures, scene.shadow_pipeline.pipeline == shadow_pipeline &&
                               scene.mesh.record == mesh_record &&
                               scene.shadow_texture.record == texture_record &&
                               scene.shadow_cube_view.record == cube_record &&
                               scene.shadow_sampler.record == sampler_record &&
                               scene.scene_layout.record == scene_layout_record &&
                               scene.scene_group.group_record == group_record,
              "the format rebuild replaced a format-independent resource");

        // Restore the offscreen pipeline format for the remaining checks.
        tgpu.release(*scene.scene_pipeline);
        tgpu.release(*scene.marker_pipeline);
    }

    scene.format = SMOKE_FORMAT;
    scene_pipeline, marker_pipeline, rebuilt = create_point_light_color_pipelines(root, scene);

    check(checks, failures, rebuilt && use_color_pipeline_state(scene, scene_pipeline, marker_pipeline),
          "could not restore the offscreen colour pipelines");

    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root) == before,
              "the format rebuild changed the live record count from % to %", before,
              tgpu.rootLiveCount(root));
    }
}

// Assigns both rebuilt pipelines and rebinds the states.
use_color_pipeline_state :: (scene: *Point_Light_Scene, scene_pipeline, marker_pipeline: tgpu.Bound_Render_Pipeline) -> bool {
    if !scene_pipeline.pipeline || !marker_pipeline.pipeline return false;

    scene.scene_pipeline = scene_pipeline;
    scene.marker_pipeline = marker_pipeline;

    return use_point_light_pipelines(scene);
}

// Validation rejections: wrong view dimension, released resources, colour attachments on a
// depth-only pipeline, depth-only targets on a colour pipeline, a depth-only pass after colour,
// and invalid pipeline constants.
smoke_rejection_checks :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                           scene: *Point_Light_Scene, frame: *Point_Light_Frame,
                           checks: *s64, failures: *s64) {
    smoke_constant_rejections(instance, device, root, scene, checks, failures);

    attachment: tgpu.Color_Attachment;
    attachment.view = frame.readable.native_view;
    attachment.format = SMOKE_FORMAT;
    attachment.clear_value = POINT_LIGHT_CLEAR;

    depth: tgpu.Depth_Attachment;
    depth.view = frame.targets.depth.native_view;

    // A 2D face view cannot stand in for the cube.
    wrong_entries: [6] tgpu.Named_Entry = .[
        tgpu.namedEntry("camera", scene.camera),
        tgpu.namedDepthCubeEntry("shadow_depth_cube", scene.shadow_face_views[0]),
        tgpu.namedSamplerEntry("shadow_sampler", scene.shadow_sampler),
        tgpu.namedEntry("light", scene.light),
        tgpu.namedEntry("shadow_params", scene.shadow_params),
        tgpu.namedEntry("samples", scene.samples),
    ];

    _, wrong_ok := tgpu.createBindGroup(root, scene.scene_layout, wrong_entries);
    check(checks, failures, !wrong_ok, "a 2D face view was accepted as the shadow cube");

    // Incompatible targets.
    colour_on_shadow := tgpu.withColorAttachment(scene.shadow_states[0], attachment);
    check(checks, failures, colour_on_shadow.state.pipeline.pipeline == null,
          "a depth-only pipeline accepted a colour attachment");

    depth_on_scene := tgpu.withDepthOnlyTarget(scene.scene_state, depth);
    check(checks, failures, depth_on_scene.state.pipeline.pipeline == null,
          "a colour pipeline accepted a depth-only target");

    // A depth-only pass must come before colour passes.
    colour_draw_target := tgpu.withColorAttachment(scene.scene_state, attachment);
    colour_draw_target = tgpu.withDepthAttachment(colour_draw_target, depth);

    shadow_depth: tgpu.Depth_Attachment;
    shadow_depth.view = scene.shadow_face_views[0].native_view;
    depth_target := tgpu.withDepthOnlyTarget(scene.shadow_states[0], shadow_depth);

    ordered: [2] tgpu.Frame_Draw = .[
        tgpu.frameDrawIndexed(colour_draw_target, POINT_LIGHT_CUBE_INDEX_COUNT,
                              POINT_LIGHT_INSTANCE_COUNT),
        tgpu.frameDrawIndexed(depth_target, POINT_LIGHT_CUBE_INDEX_COUNT,
                              POINT_LIGHT_INSTANCE_COUNT),
    ];

    check(checks, failures, tgpu.drawMany(ordered) == .Failed,
          "a colour pass before a depth-only pass was accepted");

    // Final-only resolve chains: an intermediate pass needs a later resolving pass on the same
    // explicit view, and it may not name a resolve target of its own.
    msaa_attachment := attachment;
    msaa_attachment.view = frame.targets.msaa.native_view;
    msaa_attachment.resolve_view = null;

    chain_target := tgpu.withColorAttachment(scene.scene_state, msaa_attachment);
    chain_target = tgpu.withDepthAttachment(chain_target, depth);
    chain_draw := tgpu.frameDrawIndexed(chain_target, POINT_LIGHT_CUBE_INDEX_COUNT,
                                        POINT_LIGHT_INSTANCE_COUNT);
    chain_draw.resolve_with_final = true;

    solo: [1] tgpu.Frame_Draw = .[chain_draw];
    check(checks, failures, tgpu.drawMany(solo) == .Failed,
          "a resolve chain without a final pass was accepted");

    final_attachment := msaa_attachment;
    final_attachment.resolve_view = frame.readable.native_view;
    final_target := tgpu.withColorAttachment(scene.scene_state, final_attachment);
    final_target = tgpu.withDepthAttachment(final_target, depth);
    final_draw := tgpu.frameDrawIndexed(final_target, POINT_LIGHT_CUBE_INDEX_COUNT,
                                        POINT_LIGHT_INSTANCE_COUNT);

    wrong_view := msaa_attachment;
    wrong_view.view = frame.readable.native_view;
    wrong_view.resolve_view = frame.readable.native_view;
    wrong_target := tgpu.withColorAttachment(scene.scene_state, wrong_view);
    wrong_target = tgpu.withDepthAttachment(wrong_target, depth);

    mismatched: [2] tgpu.Frame_Draw = .[
        chain_draw,
        tgpu.frameDrawIndexed(wrong_target, POINT_LIGHT_CUBE_INDEX_COUNT,
                              POINT_LIGHT_INSTANCE_COUNT),
    ];
    check(checks, failures, tgpu.drawMany(mismatched) == .Failed,
          "a final resolve on a different colour view was accepted");

    resolved_chain := chain_draw;
    resolved_chain.target.attachment.resolve_view = frame.readable.native_view;
    resolved_only: [1] tgpu.Frame_Draw = .[resolved_chain];
    check(checks, failures, tgpu.drawMany(resolved_only) == .Failed,
          "an intermediate resolve pass named its own resolve target");

    after_final: [3] tgpu.Frame_Draw = .[chain_draw, final_draw, chain_draw];
    check(checks, failures, tgpu.drawMany(after_final) == .Failed,
          "a resolve-chain pass followed the final pass");

    // A group whose sampled view was released invalidates the draw.
    temp_texture, texture_ok := tgpu.createTexture(root, .{
        width = 8,
        height = 8,
        format = POINT_LIGHT_SHADOW_FORMAT,
        usage = .RenderAttachment | .TextureBinding,
        layers = 6,
        label = "point light released-view fixture",
    });
    check(checks, failures, texture_ok, "could not create the released-view texture");

    if !texture_ok return;

    temp_view, view_ok := tgpu.createDepthCubeView(root, temp_texture);
    temp_sampler, sampler_ok := tgpu.createComparisonSampler(root);
    check(checks, failures, view_ok && sampler_ok, "could not create the released-view resources");

    if !view_ok || !sampler_ok return;

    temp_entries: [6] tgpu.Named_Entry = .[
        tgpu.namedEntry("camera", scene.camera),
        tgpu.namedDepthCubeEntry("shadow_depth_cube", temp_view),
        tgpu.namedSamplerEntry("shadow_sampler", temp_sampler),
        tgpu.namedEntry("light", scene.light),
        tgpu.namedEntry("shadow_params", scene.shadow_params),
        tgpu.namedEntry("samples", scene.samples),
    ];

    temp_group, group_ok := tgpu.createBindGroup(root, scene.scene_layout, temp_entries);
    check(checks, failures, group_ok, "could not create the released-view group");

    if !group_ok return;

    temp_state, bound := tgpu.bindVertexBuffers(scene.scene_pipeline, tgpu.Vertex_Binding.[
        .{ layout = POINT_LIGHT_MESH_LAYOUT(), buffer = scene.mesh },
        .{ layout = POINT_LIGHT_INSTANCE_LAYOUT(), buffer = scene.instance_buffer },
    ]);

    if !bound {
        check(checks, failures, false, "could not bind the released-view state");
        return;
    }

    temp_state = tgpu.withBindGroup(temp_state, 0, temp_group);
    temp_state = tgpu.withIndexBuffer(temp_state, scene.index_buffer);
    tgpu.release(*temp_view);

    temp_target := tgpu.withColorAttachment(temp_state, attachment);
    temp_target = tgpu.withDepthAttachment(temp_target, depth);

    check(checks, failures, tgpu.drawIndexed(temp_target, POINT_LIGHT_CUBE_INDEX_COUNT,
                                             POINT_LIGHT_INSTANCE_COUNT) == .Failed,
          "a group whose sampled view was released still drew");
}

#scope_file

// One valid constant set with one rejection added. A duplicate name is rejected before any native
// work; WebGPU rejects a missing required override and an unknown key.
smoke_constant_rejections :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                              scene: *Point_Light_Scene, checks: *s64, failures: *s64) {
    duplicate_constants: [] tgpu.Pipeline_Constant = .[
        tgpu.pipelineConstantF32("SHADOW_FAR", scene.shadow_far),
        tgpu.pipelineConstantF32("SHADOW_FAR", scene.shadow_far),
    ];

    _, duplicate_ok := create_point_light_scene_pipeline(root, scene, duplicate_constants);
    check(checks, failures, !duplicate_ok, "a duplicate pipeline constant name was accepted");

    missing_constants: [] tgpu.Pipeline_Constant = .[
        tgpu.pipelineConstantF32("SHADOW_FAR", scene.shadow_far),
    ];

    wgpuDevicePushErrorScope(device, .Validation);
    missing_pipeline, missing_ok := create_point_light_scene_pipeline(root, scene, missing_constants);
    error_type, message := webgpu_pop_error_scope(instance, device);

    check(checks, failures, error_type == .Validation,
          "a missing required override was accepted: % %", error_type, message);

    if missing_ok tgpu.release(*missing_pipeline);

    unknown_constants: [] tgpu.Pipeline_Constant = .[
        tgpu.pipelineConstantF32("SHADOW_FAR", scene.shadow_far),
        tgpu.pipelineConstantU32("PCF_SAMPLES", cast(u32) scene.pcf_samples),
        tgpu.pipelineConstantF32("NOT_AN_OVERRIDE", 1.0),
    ];

    wgpuDevicePushErrorScope(device, .Validation);
    unknown_pipeline, unknown_ok := create_point_light_scene_pipeline(root, scene, unknown_constants);
    error_type, message = webgpu_pop_error_scope(instance, device);

    check(checks, failures, error_type == .Validation,
          "an unknown pipeline constant name was accepted: % %", error_type, message);

    if unknown_ok tgpu.release(*unknown_pipeline);
}

tgpu :: #import "T_WGPU";
