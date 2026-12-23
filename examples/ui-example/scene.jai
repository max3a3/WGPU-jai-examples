// Reflected circle pipeline/state and the two-pass frame for ui-example.
// The UI overlay pass belongs to the shared Microui_WGPU renderer; format
// rebuilds stage both pipelines and publish only after the WebGPU error
// scope validates, so a failed rebuild keeps the previous scene drawing.
#import "Basic";
#import "Extensions/WebGPU";
#load "ui.jai";

CIRCLE_SHADER_PATH :: "assets/ui-example/ui-example.wgsl";
UI_CLEAR :: WGPUColor.{ 0.05, 0.05, 0.08, 1.0 };

Circle_Values :: struct {
    color: [4] float32;
    frame_size: [2] float32;
}

Circle_Resources :: struct {
    circle: tgpu.Typed_Uniform(Circle_Values);
}

Ui_Example_Scene :: struct {
    ui: Ui_State;
    shader: tgpu.WGSL_Reflection;
    format: WGPUTextureFormat;
    circle_uniform: tgpu.Typed_Uniform(Circle_Values);
    last_circle: Circle_Values;
    circle_valid: bool;
    circle_pipeline: tgpu.Bound_Render_Pipeline;
    circle_groups: tgpu.Reflected_Bind_Groups;
    circle_state: tgpu.Draw_State;
}

ui_example_create_checked :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                              format: WGPUTextureFormat) -> scene: Ui_Example_Scene, success: bool {
    wgpuDevicePushErrorScope(device, .Validation);
    scene, success = ui_example_create(root, format);
    error_type, message := webgpu_pop_error_scope(instance, device);
    if error_type != .NoError {
        ui_example_release(*scene);
        log_error("ui-example: WebGPU % while creating the scene: %", error_type, message);
        return .{}, false;
    }
    if !success return .{}, false;
    return scene, true;
}

ui_example_create :: (root: *tgpu.Root, format: WGPUTextureFormat) -> scene: Ui_Example_Scene, success: bool {
    scene.format = format;

    scene.shader, success = tgpu.reflectWGSLFiles(.[CIRCLE_SHADER_PATH]);
    if !success {
        ui_example_release(*scene);
        return .{}, false;
    }

    scene.circle_pipeline, success = ui_example_circle_pipeline(root, scene.shader, format);
    if !success {
        ui_example_release(*scene);
        return .{}, false;
    }

    initial := Circle_Values.{
        color = float32.[1.0, 0.0, 0.0, 1.0],
        frame_size = float32.[1.0, 1.0],
    };
    scene.circle_uniform, success = tgpu.createUniform(root, scene.circle_pipeline, "circle", Circle_Values, initial);
    if !success {
        ui_example_release(*scene);
        return .{}, false;
    }

    bundle, bound := ui_example_bind_circle(root, scene.circle_pipeline, scene.circle_uniform);
    if !bound {
        ui_example_release(*scene);
        return .{}, false;
    }
    scene.circle_groups = bundle.groups;
    scene.circle_state = bundle.state;

    if !ui_new(*scene.ui, root, format) {
        ui_example_release(*scene);
        return .{}, false;
    }

    return scene, true;
}

ui_example_circle_pipeline :: (root: *tgpu.Root, shader: tgpu.WGSL_Reflection,
                               format: WGPUTextureFormat) -> tgpu.Bound_Render_Pipeline, bool {
    return tgpu.createReflectedRenderPipeline(root, shader, .{ target_format = format },
                                              "circle_vs", "circle_fs");
}

Ui_Bundle :: struct {
    groups: tgpu.Reflected_Bind_Groups;
    state: tgpu.Draw_State;
}

// Builds the circle groups+state for one pipeline. On failure the new pipeline is released.
ui_example_bind_circle :: (root: *tgpu.Root, pipeline: tgpu.Bound_Render_Pipeline,
                           uniform: tgpu.Typed_Uniform(Circle_Values))
    -> bundle: Ui_Bundle, success: bool {
    bundle.groups, success = tgpu.createBindGroups(root, pipeline, Circle_Resources.{ circle = uniform });
    if !success {
        tgpu.release(*pipeline);
        return .{}, false;
    }

    state: tgpu.Draw_State;
    state.pipeline = pipeline;
    bundle.state = tgpu.withBindGroups(state, bundle.groups);
    if !bundle.state.pipeline.pipeline {
        tgpu.release(*bundle.groups);
        tgpu.release(*pipeline);
        return .{}, false;
    }

    return bundle, true;
}

// Replacement pipelines/groups/states for one format, unstaged from the
// scene until publish. Validation happens in the caller's error scope.
Ui_Candidates :: struct {
    circle_pipeline: tgpu.Bound_Render_Pipeline;
    circle_groups: tgpu.Reflected_Bind_Groups;
    circle_state: tgpu.Draw_State;
    #if OS != .WASM {
        ui_pipeline: mui.Renderer_Pipeline;
    }
}

ui_example_stage_rebuild :: (root: *tgpu.Root, scene: *Ui_Example_Scene,
                             format: WGPUTextureFormat) -> candidates: Ui_Candidates, success: bool {
    candidates.circle_pipeline, success = ui_example_circle_pipeline(root, scene.shader, format);
    if !success return .{}, false;

    bundle, bound := ui_example_bind_circle(root, candidates.circle_pipeline, scene.circle_uniform);
    if !bound return .{}, false;
    candidates.circle_groups = bundle.groups;
    candidates.circle_state = bundle.state;

    #if OS != .WASM {
        candidates.ui_pipeline, success = mui.stage_renderer_pipeline(scene.ui.renderer, format);
        if !success {
            ui_example_release_candidates(*candidates);
            return .{}, false;
        }
    }
    return candidates, true;
}

ui_example_release_candidates :: (candidates: *Ui_Candidates) {
    tgpu.release(*candidates.circle_groups);
    tgpu.release(*candidates.circle_pipeline);
    #if OS != .WASM {
        mui.release_renderer_pipeline(*candidates.ui_pipeline);
    }
    candidates.* = .{};
}

// Publishes staged replacements: the old bundles are released only now that
// the replacements have validated.
ui_example_publish_rebuild :: (scene: *Ui_Example_Scene, candidates: *Ui_Candidates, format: WGPUTextureFormat) {
    tgpu.release(*scene.circle_groups);
    tgpu.release(*scene.circle_pipeline);

    #if OS != .WASM {
        mui.publish_renderer_pipeline(scene.ui.renderer, candidates.ui_pipeline);
    }
    scene.circle_pipeline = candidates.circle_pipeline;
    scene.circle_groups = candidates.circle_groups;
    scene.circle_state = candidates.circle_state;
    scene.format = format;
    candidates.* = .{};
}

ui_example_rebuild_checked :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                               scene: *Ui_Example_Scene, format: WGPUTextureFormat) -> bool {
    wgpuDevicePushErrorScope(device, .Validation);
    candidates, staged := ui_example_stage_rebuild(root, scene, format);
    error_type, message := webgpu_pop_error_scope(instance, device);

    if error_type != .NoError || !staged {
        if error_type != .NoError log_error("ui-example: WebGPU % while rebuilding: %", error_type, message);
        ui_example_release_candidates(*candidates);
        return false;
    }

    ui_example_publish_rebuild(scene, *candidates, format);
    return true;
}

ui_example_circle_values :: (scene: *Ui_Example_Scene, width, height: s32) -> Circle_Values {
    values: Circle_Values;
    values.frame_size = float32.[cast(float32) width, cast(float32) height];
    // The circle's backdrop is the same clear color on every frame.
    opacity := cast(float32) scene.ui.color.a / 255.0;
    background := 1.0 - opacity;
    values.color = float32.[
        (cast(float32) scene.ui.color.r / 255.0) * opacity + cast(float32) UI_CLEAR.r * background,
        (cast(float32) scene.ui.color.g / 255.0) * opacity + cast(float32) UI_CLEAR.g * background,
        (cast(float32) scene.ui.color.b / 255.0) * opacity + cast(float32) UI_CLEAR.b * background,
        1.0,
    ];
    return values;
}

ui_example_circle_equal :: (a, b: Circle_Values) -> bool {
    for index: 0..3 if a.color[index] != b.color[index] return false;
    for index: 0..1 if a.frame_size[index] != b.frame_size[index] return false;
    return true;
}

// Writes the circle uniform only when the (possibly fine-tuned) color or
// drawable size changed.
ui_example_sync_circle :: (root: *tgpu.Root, scene: *Ui_Example_Scene, width, height: s32) -> bool {
    desired := ui_example_circle_values(scene, width, height);
    if scene.circle_valid && ui_example_circle_equal(desired, scene.last_circle) return true;

    if !tgpu.write(root, scene.circle_uniform, desired) return false;
    scene.last_circle = desired;
    scene.circle_valid = true;
    return true;
}

// One frame: circle pass (clear/store) then the MicroUI overlay pass
// (load/store) in a single drawMany. Exactly one of view/canvas is set.
// Temporary storage is rewound to the entry mark on every exit; the final
// UI evaluation's command text only needs to live until mui.frame consumes it.
ui_example_render :: (root: *tgpu.Root, scene: *Ui_Example_Scene, width, height: s32,
                      view: WGPUTextureView = null, canvas: *tgpu.Canvas_Context = null) -> tgpu.Draw_Outcome {
    mark := get_temporary_storage_mark();
    defer set_temporary_storage_mark(mark);

    if width <= 0 || height <= 0 return .Skipped;

    if (view == null) == (canvas == null) {
        log_error("ui-example: a frame needs exactly one of an offscreen view or a canvas");
        return .Failed;
    }

    ui_evaluate(*scene.ui);
    if !ui_example_sync_circle(root, scene, width, height) return .Failed;

    circle_attachment: tgpu.Color_Attachment;
    circle_attachment.clear_value = UI_CLEAR;

    if canvas {
        circle_attachment.context = canvas;
    } else {
        circle_attachment.view = view;
    }

    circle_target := tgpu.withColorAttachment(scene.circle_state, circle_attachment);
    if !circle_target.state.pipeline.pipeline {
        log_error("ui-example: could not prepare a render target");
        return .Failed;
    }

    // Fixed two-entry batch (circle, then the UI overlay). Only the populated
    // prefix is submitted, so an empty overlay is a one-pass frame.
    draws: [2] tgpu.Frame_Draw;
    count: s64;
    draws[count] = tgpu.frameDraw(circle_target, 3);
    count += 1;

    #if OS != .WASM {
        ui_attachment := circle_attachment;
        ui_attachment.load_op = .Load;
        ui_draw, ui_count, ui_ok := mui.frame(scene.ui.renderer, width, height, ui_attachment);
        if !ui_ok return .Failed;

        if ui_count > 0 {
            draws[count] = tgpu.frameDraw(ui_draw, ui_count);
            count += 1;
        }
    }
    return tgpu.drawMany(array_view(draws, 0, count));
}

ui_example_release :: (scene: *Ui_Example_Scene) {
    tgpu.release(*scene.circle_groups);
    tgpu.release(*scene.circle_pipeline);
    tgpu.release(*scene.circle_uniform);
    tgpu.release(*scene.shader);
    ui_release(*scene.ui);
    scene.* = .{};
}
