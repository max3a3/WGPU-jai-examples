// Per-size MSAA colour and depth targets, and the six shadow passes plus two colour passes that
// make one point-light frame.
#import "Basic";
#import "Extensions/WebGPU";

POINT_LIGHT_FRAME_PASSES :: 8;

Point_Light_Targets :: struct {
    msaa: tgpu.Texture;
    depth: tgpu.Texture;
    width: s32;
    height: s32;
}

create_point_light_targets :: (root: *tgpu.Root, width, height: s32, format: WGPUTextureFormat) -> targets: Point_Light_Targets, success: bool {
    targets.width = width;
    targets.height = height;

    targets.msaa, success = tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = format,
        sample_count = POINT_LIGHT_SAMPLE_COUNT,
        label = "point light msaa",
    });

    if !success return .{}, false;

    targets.depth, success = tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = POINT_LIGHT_SHADOW_FORMAT,
        sample_count = POINT_LIGHT_SAMPLE_COUNT,
        label = "point light depth",
    });

    if !success return .{}, false;

    return targets, true;
}

release_point_light_targets :: (targets: *Point_Light_Targets) {
    tgpu.release(*targets.msaa);
    tgpu.release(*targets.depth);

    targets.width = 0;
    targets.height = 0;
}

// Recreates the MSAA colour and depth targets when the drawable size changed. Returns true when
// they already match.
recreate_point_light_targets :: (root: *tgpu.Root, targets: *Point_Light_Targets,
                                 width, height: s32, format: WGPUTextureFormat) -> bool {
    if targets.msaa.root && targets.width == width && targets.height == height return true;

    release_point_light_targets(targets);

    created, success := create_point_light_targets(root, width, height, format);

    if !success return false;

    targets.* = created;

    return true;
}

// Updates the orbiting cubes and uploads the whole instance array.
write_point_light_instances :: (root: *tgpu.Root, scene: *Point_Light_Scene, time: float) -> bool {
    point_light_update_boxes(*scene.boxes, time);
    point_light_fill_instances(*scene.boxes, *scene.instances);

    return tgpu.write(root, scene.instance_buffer, scene.instances);
}

write_point_light_camera :: (root: *tgpu.Root, scene: *Point_Light_Scene, aspect: float) -> bool {
    point_light_camera_support.orbit_set_aspect(*scene.camera_control, aspect);

    return tgpu.write(root, scene.camera, point_light_camera_data(scene.camera_control));
}

// One frame's uploads: the animated instances first, then the camera when its parameters changed.
point_light_update_frame :: (root: *tgpu.Root, scene: *Point_Light_Scene, time: float, aspect: float,
                             camera_dirty: bool) -> bool {
    if !write_point_light_instances(root, scene, time) return false;
    if camera_dirty if !write_point_light_camera(root, scene, aspect) return false;

    return true;
}

// Records six indexed shadow draws into the cube faces, then the scene and the light marker.
//
// With `single_resolve` (the default) the scene pass stores its 4x MSAA colour and depth without
// resolving; the marker loads both and performs the frame's only resolve. With it off, both colour
// passes resolve, which is the reference's two-resolve route used for the smoke comparison.
draw_point_light :: (scene: *Point_Light_Scene, targets: *Point_Light_Targets,
                     resolve_view: WGPUTextureView = null,
                     resolve_context: *tgpu.Canvas_Context = null,
                     single_resolve := true) -> tgpu.Draw_Outcome {
    if !scene.shadow_pipeline.pipeline || !scene.scene_pipeline.pipeline ||
       !scene.marker_pipeline.pipeline {
        log_error("point light: the pipelines are not ready");
        return .Failed;
    }

    if resolve_view && resolve_context {
        log_error("point light: a frame resolves into a view or a context, not both");
        return .Failed;
    }

    if single_resolve && !resolve_view && !resolve_context {
        log_error("point light: a single-resolve frame needs a resolve view or context");
        return .Failed;
    }

    draws: [POINT_LIGHT_FRAME_PASSES] tgpu.Frame_Draw;

    for index: 0..5 {
        views := *scene.shadow_face_views[index];

        if !views.native_view {
            log_error("point light: shadow face % has no view", index);
            return .Failed;
        }

        depth: tgpu.Depth_Attachment;
        depth.view = views.native_view;

        target := tgpu.withDepthOnlyTarget(scene.shadow_states[index], depth);

        if !target.state.pipeline.pipeline {
            log_error("point light: could not prepare shadow target %", index);
            return .Failed;
        }

        draws[index] = tgpu.frameDrawIndexed(target, POINT_LIGHT_CUBE_INDEX_COUNT,
                                            POINT_LIGHT_INSTANCE_COUNT);
    }

    attachment: tgpu.Color_Attachment;
    attachment.view = targets.msaa.native_view;
    attachment.resolve_view = resolve_view;
    attachment.resolve_context = resolve_context;
    attachment.format = targets.msaa.format;
    attachment.clear_value = POINT_LIGHT_CLEAR;

    depth_attachment: tgpu.Depth_Attachment;
    depth_attachment.view = targets.depth.native_view;

    if !attachment.view || !depth_attachment.view {
        log_error("point light: the colour passes need the MSAA and depth targets");
        return .Failed;
    }

    scene_attachment := attachment;

    if single_resolve {
        scene_attachment.resolve_view = null;
        scene_attachment.resolve_context = null;
    }

    scene_target := tgpu.withColorAttachment(scene.scene_state, scene_attachment);
    scene_target = tgpu.withDepthAttachment(scene_target, depth_attachment);

    if !scene_target.state.pipeline.pipeline {
        log_error("point light: could not prepare the scene attachment");
        return .Failed;
    }

    scene_draw := tgpu.frameDrawIndexed(scene_target, POINT_LIGHT_CUBE_INDEX_COUNT,
                                        POINT_LIGHT_INSTANCE_COUNT);
    scene_draw.resolve_with_final = single_resolve;
    draws[6] = scene_draw;

    attachment.load_op = .Load;
    depth_attachment.load_op = .Load;

    marker_target := tgpu.withColorAttachment(scene.marker_state, attachment);
    marker_target = tgpu.withDepthAttachment(marker_target, depth_attachment);

    if !marker_target.state.pipeline.pipeline {
        log_error("point light: could not prepare the marker attachment");
        return .Failed;
    }

    draws[7] = tgpu.frameDrawIndexed(marker_target, POINT_LIGHT_CUBE_INDEX_COUNT);

    return tgpu.drawMany(draws);
}

#scope_file

tgpu :: #import "T_WGPU";
