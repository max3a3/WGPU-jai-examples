// CPU, pixel and rebuild checks for the Metals smoke. Loaded after the scene and offscreen helpers.
#import "Basic";
#import "Math";

metals_cpu_checks :: (checks: *s64, failures: *s64) {
    controls := default_metals_controls();
    expected: [METALS_CONTROL_COUNT] float32;
    expected = float32.[0.48, 0.53, 0.58, 0.25, 0.28, 0.31, 30, 0.06, 0.75, 32, 0.001];
    bad_defaults: s64;
    for value, index: controls.values {
        if !near_float(value, expected[index], 0.000001) bad_defaults += 1;
    }
    check(checks, failures, bad_defaults == 0, "% material defaults differ from main.ts", bad_defaults);
    check(checks, failures, size_of(Metals_Vertex) == 24 && size_of(Scene_Values) == 144 &&
                           size_of(Steel_Values) == 68,
          "host sizes are vertex %, scene %, steel %; expected 24, 144 and 68",
          size_of(Metals_Vertex), size_of(Scene_Values), size_of(Steel_Values));

    // One positive step for every numeric parameter and one colour channel.
    controls = default_metals_controls();
    metals_select_control(*controls, METALS_BASE_R);
    metals_adjust_selected(*controls, 1);
    metals_select_control(*controls, METALS_SCRATCH_SCALE);
    metals_adjust_selected(*controls, 1);
    metals_select_control(*controls, METALS_SCRATCH_WIDTH);
    metals_adjust_selected(*controls, 1);
    metals_select_control(*controls, METALS_SPECULAR);
    metals_adjust_selected(*controls, 1);
    metals_select_control(*controls, METALS_SHININESS);
    metals_adjust_selected(*controls, 1);
    metals_select_control(*controls, METALS_RELIEF);
    metals_adjust_selected(*controls, 1);
    check(checks, failures,
          near_float(controls.values[METALS_BASE_R], 0.49, 0.000001) &&
          near_float(controls.values[METALS_SCRATCH_SCALE], 31, 0.000001) &&
          near_float(controls.values[METALS_SCRATCH_WIDTH], 0.065, 0.000001) &&
          near_float(controls.values[METALS_SPECULAR], 0.8, 0.000001) &&
          near_float(controls.values[METALS_SHININESS], 33, 0.000001) &&
          near_float(controls.values[METALS_RELIEF], 0.0015, 0.000001),
          "native control steps do not match the reference increments");

    // Width and relief are independent: zeroing either leaves the other at its default.
    controls = default_metals_controls();
    metals_select_control(*controls, METALS_SCRATCH_WIDTH);
    for _: 0..11 metals_adjust_selected(*controls, -1);
    check(checks, failures, near_float(controls.values[METALS_SCRATCH_WIDTH], 0, 0.000001) &&
                           near_float(controls.values[METALS_RELIEF], 0.001, 0.000001),
          "zeroing scratch width also changed relief");

    controls = default_metals_controls();
    metals_select_control(*controls, METALS_RELIEF);
    for _: 0..1 metals_adjust_selected(*controls, -1);
    check(checks, failures, near_float(controls.values[METALS_SCRATCH_WIDTH], 0.06, 0.000001) &&
                           near_float(controls.values[METALS_RELIEF], 0, 0.000001),
          "zeroing relief also changed scratch width");

    // Exact numeric limits from Tweakpane, plus selection wraparound.
    limits: [5] s32 = .[METALS_SCRATCH_SCALE, METALS_SCRATCH_WIDTH, METALS_SPECULAR,
                        METALS_SHININESS, METALS_RELIEF];
    minima: [5] float32 = float32.[5, 0, 0, 2, 0];
    maxima: [5] float32 = float32.[80, 0.15, 2, 128, 0.01];
    bad_limits: s64;
    for limit, index: limits {
        controls = default_metals_controls();
        metals_select_control(*controls, limit);
        metals_adjust_selected(*controls, 1000);
        if !near_float(controls.values[limit], maxima[index], 0.000001) bad_limits += 1;
        metals_adjust_selected(*controls, -1000);
        if !near_float(controls.values[limit], minima[index], 0.000001) bad_limits += 1;
    }
    check(checks, failures, bad_limits == 0, "% numeric control limits are wrong", bad_limits);
    controls.selected = 0;
    metals_cycle_control(*controls, -1);
    check(checks, failures, controls.selected == METALS_RELIEF, "control selection did not wrap upward");
    metals_cycle_control(*controls, 1);
    check(checks, failures, controls.selected == 0, "control selection did not wrap downward");

    camera := metals_camera_start(320, 200);
    scene := metals_scene_values(*camera, 2.0);
    expected_model := rotateY(rotateX(IDENTITY, 0.3), 1.0);
    expected_vp := perspective(METALS_FOV_Y, 1.6, METALS_NEAR, METALS_FAR) *
                   lookAt(METALS_CAMERA_POSITION, METALS_CAMERA_TARGET, METALS_CAMERA_UP);
    model_bad: s64;
    vp_bad: s64;
    for index: 0..15 {
        if !near_float(scene.model.values[index], expected_model.values[index], 0.000001) model_bad += 1;
        if !near_float(scene.viewProjection.values[index], expected_vp.values[index], 0.000001) vp_bad += 1;
    }
    check(checks, failures, model_bad == 0, "% model matrix elements have the wrong rotation order", model_bad);
    check(checks, failures, vp_bad == 0, "% view-projection elements have the wrong camera or projection", vp_bad);

    controls = default_metals_controls();
    steel := metals_material(*controls);
    check(checks, failures, steel.baseColor[3] == 1 && steel.scratchColor[3] == 1 &&
                           steel.cameraPosition[0] == 0 && steel.cameraPosition[1] == 0 &&
                           steel.cameraPosition[2] == 3.8 && steel.cameraPosition[3] == 1,
          "material alpha or cameraPosition is not fixed by the reference");
}

Metals_Frame_Stats :: struct {
    covered: s64;
    min_brightness: s64;
    max_brightness: s64;
    min_x: s64;
    max_x: s64;
    min_y: s64;
    max_y: s64;
}

metals_frame_stats :: (pixels: [] u8, width, height: s32) -> stats: Metals_Frame_Stats {
    stats.min_brightness = 1_000_000;
    stats.min_x = width;
    stats.min_y = height;
    for pixel_index: 0..cast(s64) width * cast(s64) height - 1 {
        base := pixel_index * 4;
        if metals_pixel_near(pixels, base, METALS_CLEAR_RGB, 1) continue;

        brightness := cast(s64) pixels[base] + cast(s64) pixels[base + 1] + cast(s64) pixels[base + 2];
        x := pixel_index % cast(s64) width;
        y := pixel_index / cast(s64) width;
        stats.covered += 1;
        if brightness < stats.min_brightness stats.min_brightness = brightness;
        if brightness > stats.max_brightness stats.max_brightness = brightness;
        if x < stats.min_x stats.min_x = x;
        if x > stats.max_x stats.max_x = x;
        if y < stats.min_y stats.min_y = y;
        if y > stats.max_y stats.max_y = y;
    }
    if stats.covered == 0 stats.min_brightness = 0;
    return stats;
}

metals_frame_checks :: (pixels: [] u8, width, height: s32, checks: *s64, failures: *s64) {
    check(checks, failures, pixels.count == cast(s64) width * height * 4,
          "% x % frame has % bytes", width, height, pixels.count);
    if pixels.count != cast(s64) width * height * 4 return;

    corners: [4][2] s32 = .[s32.[2, 2], s32.[width - 3, 2], s32.[2, height - 3], s32.[width - 3, height - 3]];
    bad_corners: s64;
    for corner: corners {
        pixel := metals_pixel_at(pixels, cast(s64) width, cast(s64) corner[0], cast(s64) corner[1]);
        if !metals_pixel_matches(pixel, METALS_CLEAR_RGB, 2) bad_corners += 1;
    }
    check(checks, failures, bad_corners == 0, "% x % has % non-clear corners", width, height, bad_corners);

    stats := metals_frame_stats(pixels, width, height);
    minimum_cover := cast(s64) height * cast(s64) height / 12;
    check(checks, failures, stats.covered > minimum_cover,
          "% x % sphere covers only % pixels", width, height, stats.covered);
    check(checks, failures, stats.max_brightness - stats.min_brightness > 50,
          "% x % brightness spans only % to %", width, height, stats.min_brightness, stats.max_brightness);

    center := metals_pixel_at(pixels, cast(s64) width, cast(s64) (width / 2), cast(s64) (height / 2));
    check(checks, failures, !metals_pixel_matches(center, METALS_CLEAR_RGB, 1),
          "% x % centre pixel is clear", width, height);
    check(checks, failures, abs(stats.min_x + stats.max_x - cast(s64) width) <= 8 &&
                           abs(stats.min_y + stats.max_y - cast(s64) height) <= 8,
          "% x % silhouette is not centred: x %..%, y %..%",
          width, height, stats.min_x, stats.max_x, stats.min_y, stats.max_y);
    check(checks, failures, stats.max_x - stats.min_x > cast(s64) height / 4 &&
                           stats.max_x - stats.min_x < cast(s64) height * 3 / 5 &&
                           stats.max_y - stats.min_y > cast(s64) height / 4 &&
                           stats.max_y - stats.min_y < cast(s64) height * 3 / 5,
          "% x % silhouette has unexpected extents", width, height);
}

Metals_Comparison :: struct {
    changed_covered: s64;
    background_changed: s64;
}

metals_compare_frames :: (a, b: [] u8, width, height: s32, tolerance: s32) -> comparison: Metals_Comparison {
    if a.count != cast(s64) width * height * 4 || b.count != a.count return comparison;

    for pixel_index: 0..a.count / 4 - 1 {
        base := pixel_index * 4;
        a_clear := metals_pixel_near(a, base, METALS_CLEAR_RGB, 1);
        b_clear := metals_pixel_near(b, base, METALS_CLEAR_RGB, 1);
        if a_clear && b_clear {
            different: bool;
            for channel: 0..3 {
                if a[base + channel] != b[base + channel] different = true;
            }
            if different comparison.background_changed += 1;
            continue;
        }

        for channel: 0..3 {
            if abs(cast(s32) a[base + channel] - cast(s32) b[base + channel]) > tolerance {
                comparison.changed_covered += 1;
                break;
            }
        }
    }
    return comparison;
}

metals_write_png :: (checks: *s64, failures: *s64, path: string, pixels: [] u8,
                     width, height: s32) {
    if pixels.count != cast(s64) width * height * 4 {
        check(checks, failures, false, "cannot write % from % pixels", path, pixels.count);
        return;
    }
    image := Image.{ width = width, height = height, format = .RGBA8, pixels = pixels };
    png, error := encode_image(image, .PNG);
    if error.kind != .NONE {
        check(checks, failures, false, "could not encode %: %", path, error.message);
        return;
    }
    defer array_free(png);
    check(checks, failures, write_entire_file(path, png.data, png.count), "could not write %", path);
}

metals_rebuild_format :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                          scene: *Metals_Scene, format: WGPUTextureFormat,
                          checks: *s64, failures: *s64) {
    ok := rebuild_metals_pipeline_checked(instance, device, root, scene, format);
    check(checks, failures, ok && scene.pipeline.pipeline != null && scene.pipeline.color_format == format &&
                           scene.pipeline.has_depth && scene.pipeline.depth_format == METALS_DEPTH_FORMAT &&
                           scene.pipeline.sample_count == 1 && scene.groups.count == 2,
          "reflected pipeline rebuild for % failed", format);
    if ok {
        check(checks, failures, scene.state.pipeline.pipeline == scene.pipeline.pipeline &&
                               scene.state.has_index_buffer,
              "reflected pipeline rebuild for % did not rebind the draw state", format);
    }
}

metals_pipeline_rebuild_checks :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                                   scene: *Metals_Scene, checks: *s64, failures: *s64) {
    vertex_record := scene.vertex_buffer.record;
    index_record := scene.index_buffer.record;
    scene_record := scene.scene_uniform.buffer.record;
    scene_state := scene.scene_uniform.state_record;
    steel_record := scene.steel_uniform.buffer.record;
    steel_state := scene.steel_uniform.state_record;
    #if tgpu.LEDGER_DEBUG {
        before := tgpu.rootLiveCount(root);
    }

    metals_rebuild_format(instance, device, root, scene, .BGRA8Unorm, checks, failures);
    metals_rebuild_format(instance, device, root, scene, SMOKE_FORMAT, checks, failures);
    check(checks, failures, scene.vertex_buffer.record == vertex_record &&
                           scene.index_buffer.record == index_record &&
                           scene.scene_uniform.buffer.record == scene_record &&
                           scene.scene_uniform.state_record == scene_state &&
                           scene.steel_uniform.buffer.record == steel_record &&
                           scene.steel_uniform.state_record == steel_state,
          "format rebuild replaced mesh or uniform handles instead of reusing them");
    #if tgpu.LEDGER_DEBUG {
        after := tgpu.rootLiveCount(root);
        check(checks, failures, after == before,
              "format rebuild changed the live ledger count from % to %", before, after);
    }

    saved_stride := scene.steel_uniform.record.stride;
    scene.steel_uniform.record.stride = 76;
    schema_failed := rebuild_metals_pipeline_checked(instance, device, root, scene, SMOKE_FORMAT);
    scene.steel_uniform.record.stride = saved_stride;
    check(checks, failures, !schema_failed && scene.pipeline.root == null && scene.groups.count == 0 &&
                           scene.state.pipeline.pipeline == null,
          "a post-pipeline schema failure left stale handles or leaked the replacement pipeline");
    schema_recovered := rebuild_metals_pipeline_checked(instance, device, root, scene, SMOKE_FORMAT);
    check(checks, failures, schema_recovered && scene.pipeline.pipeline != null && scene.groups.count == 2,
          "a valid rebuild after schema failure did not recover");

    failed := rebuild_metals_pipeline_checked(instance, device, root, scene, .Depth24Plus);
    check(checks, failures, !failed && scene.pipeline.root == null && scene.groups.count == 0 &&
                           scene.state.pipeline.pipeline == null,
          "a failed rebuild left stale pipeline/group/state handles");
    recovered := rebuild_metals_pipeline_checked(instance, device, root, scene, SMOKE_FORMAT);
    check(checks, failures, recovered && scene.pipeline.pipeline != null && scene.groups.count == 2,
          "a valid rebuild after failure did not recover");
    check(checks, failures, scene.stats.shader_files_loaded == 2 && scene.stats.shader_parses == 1,
          "format rebuilds reloaded or reparsed WGSL");
    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root) == before,
              "failed/recovered rebuild changed the live ledger count from % to %",
              before, tgpu.rootLiveCount(root));
    }
}

// Steel pane checks: scene-only baseline at a pane-sized target, pointer drags
// on both color rows and all five numeric rows, capture loss, keyboard
// mirroring, small-window scrolling, zero extent and combined format rebuilds.
METALS_GUI_W :: 800;
METALS_GUI_H :: 480;
METALS_GUI_SMALL_W :: 200;
METALS_GUI_SMALL_H :: 140;

metals_gui_render_at :: (instance: WGPUInstance, device: WGPUDevice, scene: *Metals_Scene,
                         frame: *Metals_Frame, gui: *Metals_Gui) -> [] u8 {
    wgpuDevicePushErrorScope(device, .Validation);
    outcome := metals_render_frame(scene, *frame.depth, gui, frame.width, frame.height,
                                   SMOKE_TIME, color_view = frame.color.native_view);
    error_type, message := webgpu_pop_error_scope(instance, device);
    if outcome != .Drawn || error_type != .NoError {
        log_error("metals smoke: pane frame gave % / % %", outcome, error_type, message);
        return .[];
    }
    record_metals_draw(scene, false);
    root := scene.scene_uniform.buffer.root;
    return webgpu_read_texture(instance, device, root.queue, frame.color.native_texture,
                               frame.width, frame.height);
}

metals_gui_pointer :: (kind: support.Pointer_Kind, x, y: s32,
                       wheel_delta: float = 0) -> support.Pointer_Event {
    return .{
        kind = kind,
        source = .MOUSE,
        x = cast(float) x,
        y = cast(float) y,
        wheel_delta = wheel_delta,
        button = 0,
    };
}

metals_gui_defaults_match :: (controls: *Metals_Controls) -> bool {
    expected := default_metals_controls();
    for value, index: controls.values {
        if value != expected.values[index] return false;
    }
    return true;
}

metals_gui_pane_diff :: (a, b: [] u8, width, height: s32, pane: Mu.Rect, inside: bool) -> s64 {
    if a.count != cast(s64) width * height * 4 || b.count != a.count return -1;

    changed: s64;
    for y: 0..height - 1 {
        for x: 0..width - 1 {
            in_pane := x >= pane.x - 2 && x < pane.x + pane.w + 2 &&
                       y >= pane.y - 2 && y < pane.y + pane.h + 2;
            if in_pane != inside continue;
            base := (cast(s64) y * cast(s64) width + cast(s64) x) * 4;
            for channel: 0..3 {
                if abs(cast(s32) a[base + channel] - cast(s32) b[base + channel]) > 2 {
                    changed += 1;
                    break;
                }
            }
        }
    }
    return changed;
}

metals_gui_label_lit :: (pixels: [] u8, width: s32, rect: Mu.Rect) -> bool {
    if rect.w <= 0 || rect.h <= 0 return false;
    for y: rect.y..rect.y + rect.h - 1 {
        for x: rect.x..rect.x + rect.w - 1 {
            p := metals_pixel_at(pixels, cast(s64) width, cast(s64) x, cast(s64) y);
            if p[0] > 150 && p[1] > 150 && p[2] > 150 return true;
        }
    }
    return false;
}

metals_gui_checks :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                      scene: *Metals_Scene, checks: *s64, failures: *s64) {
    gui: Metals_Gui;
    defer metals_gui_release(*gui);
    scene.stats.validation_scopes += 1;
    wgpuDevicePushErrorScope(device, .Validation);
    gui_ok := metals_gui_new(*gui, root, SMOKE_FORMAT, *scene.controls);
    gui_error, gui_message := webgpu_pop_error_scope(instance, device);
    if !gui_ok || gui_error != .NoError {
        check(checks, failures, false, "pane creation failed: % %", gui_error, gui_message);
        return;
    }

    frame: Metals_Frame;
    defer release_metals_frame(*frame);
    scene.stats.validation_scopes += 1;
    wgpuDevicePushErrorScope(device, .Validation);
    frame_ok := false;
    frame, frame_ok = make_metals_frame(root, METALS_GUI_W, METALS_GUI_H);
    frame_error, frame_message := webgpu_pop_error_scope(instance, device);
    check(checks, failures, frame_ok && frame_error == .NoError,
          "pane target creation failed: % %", frame_error, frame_message);
    if !frame_ok || frame_error != .NoError return;

    #if tgpu.LEDGER_DEBUG {
        ledger_before := tgpu.rootLiveCount(root);
    }

    metals_gui_initial_checks(instance, device, scene, *frame, *gui, checks, failures);
    metals_save_checks(*gui, checks, failures);
    metals_gui_color_checks(instance, device, scene, *frame, *gui, checks, failures);
    metals_gui_numeric_checks(instance, device, scene, *frame, *gui, checks, failures);
    metals_gui_format_checks(instance, device, root, scene, *frame, *gui, checks, failures);
    metals_gui_small_checks(instance, device, root, scene, *gui, checks, failures);

    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root) == ledger_before,
              "pane checks left % live records, expected %", tgpu.rootLiveCount(root), ledger_before);
    }

    scene.controls = default_metals_controls();
    print("metals smoke: pane overlay passes %\n", gui.overlay_passes);
}

metals_gui_initial_checks :: (instance: WGPUInstance, device: WGPUDevice, scene: *Metals_Scene,
                              frame: *Metals_Frame, gui: *Metals_Gui,
                              checks: *s64, failures: *s64) {
    scene.controls = default_metals_controls();
    baseline := metals_render_at(instance, device, scene, frame, SMOKE_TIME);
    defer array_free(baseline);

    steel_before := scene.stats.steel_writes;
    submissions_before := scene.stats.submissions;
    overlays_before := gui.overlay_passes;
    pixels := metals_gui_render_at(instance, device, scene, frame, gui);
    defer array_free(pixels);

    check(checks, failures, pixels.count == cast(s64) METALS_GUI_W * METALS_GUI_H * 4,
          "pane frame has % bytes", pixels.count);
    pane := gui.pane_rect;
    check(checks, failures, gui.rects_valid && pane.x + pane.w <= METALS_GUI_W &&
                            pane.x >= METALS_GUI_W - METALS_GUI_PANE_WIDTH - 16 &&
                            pane.y == 8 && pane.h > 100,
          "pane rect % is not anchored top-right with recorded controls", pane);
    bad_labels: s64;
    for label_rect: gui.label_rects {
        if label_rect.w <= 0 || label_rect.h <= 0 ||
           label_rect.x < pane.x || label_rect.y < pane.y ||
           label_rect.x + label_rect.w > pane.x + pane.w ||
           label_rect.y + label_rect.h > pane.y + pane.h ||
           !metals_gui_label_lit(pixels, METALS_GUI_W, label_rect) bad_labels += 1;
    }
    check(checks, failures, bad_labels == 0, "% of the seven pane labels are missing or unlit", bad_labels);
    for row: mui.Rgba_Slider_Row.[gui.steel_row, gui.scratch_row] {
        blue := row.channel_rects[2];
        check(checks, failures, blue.w > 0 && row.channel_rects[3].w == 0 &&
                                row.swatch_rect.w > 0 && row.swatch_rect.x == blue.x + blue.w + gui.style.spacing,
              "color row must place the swatch immediately after the RGB sliders");
    }

    // Nearest display bytes of the exact defaults; material values untouched.
    check(checks, failures, gui.steel_color.r == 122 && gui.steel_color.g == 135 &&
                            gui.steel_color.b == 148 && gui.steel_color.a == 255 &&
                            gui.scratch_color.r == 64 && gui.scratch_color.g == 71 &&
                            gui.scratch_color.b == 79 && gui.scratch_color.a == 255,
          "initial pane colors are steel (%, %, %, %) scratches (%, %, %, %)",
          gui.steel_color.r, gui.steel_color.g, gui.steel_color.b, gui.steel_color.a,
          gui.scratch_color.r, gui.scratch_color.g, gui.scratch_color.b, gui.scratch_color.a);
    defaults := default_metals_controls();
    bad_numeric: s64;
    for slot, index: gui.numeric {
        if slot != cast(float64) defaults.values[METALS_SCRATCH_SCALE + cast(s32) index] bad_numeric += 1;
    }
    check(checks, failures, bad_numeric == 0 && metals_gui_defaults_match(*scene.controls),
          "% numeric slots or material values differ from the exact defaults", bad_numeric);
    steel := metals_material(*scene.controls);
    check(checks, failures, steel.baseColor[3] == 1 && steel.scratchColor[3] == 1,
          "initial material alphas are % and %", steel.baseColor[3], steel.scratchColor[3]);
    check(checks, failures, scene.stats.steel_writes == steel_before,
          "startup pane frame performed % Steel writes instead of zero",
          scene.stats.steel_writes - steel_before);

    outside := metals_gui_pane_diff(baseline, pixels, METALS_GUI_W, METALS_GUI_H, pane, false);
    inside := metals_gui_pane_diff(baseline, pixels, METALS_GUI_W, METALS_GUI_H, pane, true);
    check(checks, failures, outside == 0, "pane frame changed % pixels outside the pane", outside);
    check(checks, failures, inside > 500, "pane rendered over only % pixels inside its rect", inside);
    check(checks, failures, scene.stats.submissions == submissions_before + 1 &&
                            gui.overlay_passes == overlays_before + 1,
          "two-pass frame gave % submissions and % overlay passes instead of one each",
          scene.stats.submissions - submissions_before, gui.overlay_passes - overlays_before);

    // An idle pane frame adds no Steel write either.
    idle := metals_gui_render_at(instance, device, scene, frame, gui);
    defer array_free(idle);
    check(checks, failures, scene.stats.steel_writes == steel_before &&
                            metals_gui_defaults_match(*scene.controls),
          "idle pane frame changed the material or performed a Steel write");
}

metals_gui_color_checks :: (instance: WGPUInstance, device: WGPUDevice, scene: *Metals_Scene,
                            frame: *Metals_Frame, gui: *Metals_Gui,
                            checks: *s64, failures: *s64) {
    // Steel R: press, move both directions over rendered held frames, then a
    // move+release in one batch landing past the right edge.
    scene.controls = default_metals_controls();
    base := metals_gui_render_at(instance, device, scene, frame, gui);
    defer array_free(base);

    rect := gui.steel_row.channel_rects[0];
    y := rect.y + rect.h / 2;
    press_x := rect.x + (rect.w * 3) / 4;
    metals_gui_apply_events(gui, *scene.controls, .[metals_gui_pointer(.DOWN, press_x, y)]);
    pixels := metals_gui_render_at(instance, device, scene, frame, gui);
    expected := ((press_x - rect.x) * 255) / rect.w;
    check(checks, failures, abs(cast(s32) gui.steel_color.r - expected) <= 2 &&
                            gui.steel_color.g == 135 && gui.steel_color.b == 148 &&
                            gui.steel_color.a == 255 &&
                            near_float(scene.controls.values[METALS_BASE_R],
                                       cast(float32) gui.steel_color.r / 255.0, 0.000001) &&
                            scene.controls.values[METALS_BASE_G] == 0.53 &&
                            scene.controls.values[METALS_BASE_B] == 0.58 &&
                            scene.controls.values[METALS_SCRATCH_G] == 0.28,
          "Steel R press at x % in rect % set byte % (expected %) and material %, other channels moved",
          press_x, rect, gui.steel_color.r, expected, scene.controls.values[METALS_BASE_R]);
    changed := metals_gui_pane_diff(base, pixels, METALS_GUI_W, METALS_GUI_H, gui.pane_rect, false);
    check(checks, failures, changed > 20, "Steel R drag changed only % pixels outside the pane", changed);
    array_free(pixels);

    moves: [2] s32 = .[rect.x + rect.w / 4, rect.x + (rect.w * 9) / 10];
    for move_x: moves {
        metals_gui_apply_events(gui, *scene.controls, .[metals_gui_pointer(.MOVE, move_x, y)]);
        pixels = metals_gui_render_at(instance, device, scene, frame, gui);
        want := ((move_x - rect.x) * 255) / rect.w;
        check(checks, failures, abs(cast(s32) gui.steel_color.r - want) <= 2 &&
                                gui.steel_color.g == 135 && gui.steel_color.b == 148,
              "held Steel R at x % in rect % set byte %, expected %", move_x, rect, gui.steel_color.r, want);
        array_free(pixels);
    }

    metals_gui_apply_events(gui, *scene.controls, .[
        metals_gui_pointer(.MOVE, rect.x + rect.w / 10, y),
        metals_gui_pointer(.UP, rect.x + rect.w + 4, y),
    ]);
    pixels = metals_gui_render_at(instance, device, scene, frame, gui);
    check(checks, failures, gui.steel_color.r == 255 && scene.controls.values[METALS_BASE_R] == 1,
          "move+release endpoint set Steel R byte % and material %",
          gui.steel_color.r, scene.controls.values[METALS_BASE_R]);
    array_free(pixels);

    // RGB edits preserve the opaque material. An unrelated gesture outside
    // the pane costs no scratch layout and leaves the pane idle.
    steel := metals_material(*scene.controls);
    check(checks, failures, steel.baseColor[3] == 1 && steel.scratchColor[3] == 1,
          "RGB edits changed material alpha to % / %", steel.baseColor[3], steel.scratchColor[3]);
    layout_frame := gui.ctx.frame;
    metals_gui_apply_events(gui, *scene.controls, .[
        metals_gui_pointer(.DOWN, 4, 4),
        metals_gui_pointer(.UP, 4, 4),
        metals_gui_pointer(.LOST_CAPTURE, 4, 4),
    ]);
    check(checks, failures, !gui.active && gui.ctx.frame == layout_frame,
          "an outside gesture unexpectedly ran pane layout");

    // Scratches G with a nonzero width (the default): only that channel and
    // the sphere outside the pane change.
    scene.controls = default_metals_controls();
    base2 := metals_gui_render_at(instance, device, scene, frame, gui);
    defer array_free(base2);
    srect := gui.scratch_row.channel_rects[1];
    sy := srect.y + srect.h / 2;
    metals_gui_apply_events(gui, *scene.controls,
                            .[metals_gui_pointer(.DOWN, srect.x + (srect.w * 4) / 5, sy)]);
    pixels = metals_gui_render_at(instance, device, scene, frame, gui);
    check(checks, failures, near_float(scene.controls.values[METALS_SCRATCH_G],
                                       cast(float32) gui.scratch_color.g / 255.0, 0.000001) &&
                            scene.controls.values[METALS_SCRATCH_R] == 0.25 &&
                            scene.controls.values[METALS_SCRATCH_B] == 0.31 &&
                            scene.controls.values[METALS_BASE_R] == 0.48 &&
                            scene.controls.values[METALS_BASE_G] == 0.53 &&
                            scene.controls.values[METALS_SCRATCH_WIDTH] == 0.06,
          "Scratches G drag set material % and disturbed other channels",
          scene.controls.values[METALS_SCRATCH_G]);
    changed = metals_gui_pane_diff(base2, pixels, METALS_GUI_W, METALS_GUI_H, gui.pane_rect, false);
    check(checks, failures, changed > 20, "Scratches G drag changed only % pixels outside the pane", changed);
    array_free(pixels);
    metals_gui_apply_events(gui, *scene.controls,
                            .[metals_gui_pointer(.UP, srect.x + srect.w / 5, sy)]);

    // Capture loss clears the gesture without applying its endpoints; a fresh
    // drag still works afterwards.
    scene.controls = default_metals_controls();
    pixels = metals_gui_render_at(instance, device, scene, frame, gui);
    array_free(pixels);
    rect = gui.steel_row.channel_rects[0];
    y = rect.y + rect.h / 2;
    metals_gui_apply_events(gui, *scene.controls,
                            .[metals_gui_pointer(.DOWN, rect.x + (rect.w * 3) / 4, y)]);
    pixels = metals_gui_render_at(instance, device, scene, frame, gui);
    array_free(pixels);
    held_byte := gui.steel_color.r;
    metals_gui_apply_events(gui, *scene.controls, .[metals_gui_pointer(.MOVE, rect.x + rect.w / 10, y)]);
    metals_gui_apply_events(gui, *scene.controls,
                            .[metals_gui_pointer(.LOST_CAPTURE, rect.x + rect.w, y)]);
    pixels = metals_gui_render_at(instance, device, scene, frame, gui);
    check(checks, failures, gui.steel_color.r == held_byte,
          "capture loss applied its endpoint: byte % (held %)", gui.steel_color.r, held_byte);
    array_free(pixels);

    metals_gui_apply_events(gui, *scene.controls,
                            .[metals_gui_pointer(.DOWN, rect.x + rect.w / 3, y)]);
    pixels = metals_gui_render_at(instance, device, scene, frame, gui);
    want := ((rect.w / 3) * 255) / rect.w;
    check(checks, failures, abs(cast(s32) gui.steel_color.r - want) <= 3,
          "fresh drag after capture loss set byte %, expected about %", gui.steel_color.r, want);
    array_free(pixels);
    metals_gui_apply_events(gui, *scene.controls, .[metals_gui_pointer(.UP, rect.x, y)]);

    // A keyboard edit shows in the pane next render (one Steel write for the
    // edit itself, none on the following idle frame).
    scene.controls = default_metals_controls();
    pixels = metals_gui_render_at(instance, device, scene, frame, gui);
    array_free(pixels);
    metals_select_control(*scene.controls, METALS_BASE_R);
    metals_adjust_selected(*scene.controls, 1);
    writes_before := scene.stats.steel_writes;
    pixels = metals_gui_render_at(instance, device, scene, frame, gui);
    array_free(pixels);
    check(checks, failures, gui.steel_color.r == 125 &&
                            scene.stats.steel_writes == writes_before + 1,
          "keyboard edit showed byte % with % Steel writes, expected 125 and one",
          gui.steel_color.r, scene.stats.steel_writes - writes_before);
    pixels = metals_gui_render_at(instance, device, scene, frame, gui);
    array_free(pixels);
    check(checks, failures, gui.steel_color.r == 125 &&
                            scene.stats.steel_writes == writes_before + 1,
          "idle frame after keyboard edit repeated the Steel write or lost the byte");
}

metals_gui_numeric_checks :: (instance: WGPUInstance, device: WGPUDevice, scene: *Metals_Scene,
                              frame: *Metals_Frame, gui: *Metals_Gui,
                              checks: *s64, failures: *s64) {
    defaults := default_metals_controls();
    for index: 0..4 {
        control := METALS_SCRATCH_SCALE + index;
        scene.controls = defaults;
        base := metals_gui_render_at(instance, device, scene, frame, gui);
        defer array_free(base);

        rect := gui.numeric_rects[index];
        y := rect.y + rect.h / 2;
        press_x := rect.x + (rect.w * 3) / 4;
        metals_gui_apply_events(gui, *scene.controls, .[metals_gui_pointer(.DOWN, press_x, y)]);
        pixels := metals_gui_render_at(instance, device, scene, frame, gui);

        low := cast(float64) METALS_CONTROL_MIN[control];
        high := cast(float64) METALS_CONTROL_MAX[control];
        step := cast(float64) METALS_CONTROL_STEP[control];
        raw := low + cast(float64) (press_x - rect.x) * (high - low) / cast(float64) rect.w;
        slot := gui.numeric[index];
        others_ok := true;
        for other: METALS_SCRATCH_SCALE..METALS_RELIEF {
            if other != control && scene.controls.values[other] != defaults.values[other] others_ok = false;
        }
        snapped := cast(float64) cast(s64) (slot / step + 0.5);
        on_step := abs(slot / step - snapped) < 0.01;
        check(checks, failures, slot >= low && slot <= high &&
                                abs(slot - raw) <= step * 1.5 + (high - low) / cast(float64) rect.w &&
                                on_step && others_ok &&
                                scene.controls.values[control] == cast(float32) slot &&
                                scene.controls.values[METALS_BASE_R] == defaults.values[METALS_BASE_R] &&
                                scene.controls.values[METALS_SCRATCH_G] == defaults.values[METALS_SCRATCH_G],
              "% drag set slot % / material % (raw %), on_step %, others_ok %",
              METALS_CONTROL_NAMES[control], slot, scene.controls.values[control], raw, on_step, others_ok);
        changed := metals_gui_pane_diff(base, pixels, METALS_GUI_W, METALS_GUI_H, gui.pane_rect, false);
        check(checks, failures, changed > 10,
              "% drag changed only % pixels outside the pane", METALS_CONTROL_NAMES[control], changed);
        array_free(pixels);

        held := slot;
        move_x := rect.x + rect.w / 4;
        metals_gui_apply_events(gui, *scene.controls, .[metals_gui_pointer(.MOVE, move_x, y)]);
        pixels = metals_gui_render_at(instance, device, scene, frame, gui);
        check(checks, failures, gui.numeric[index] < held &&
                                scene.controls.values[control] == cast(float32) gui.numeric[index],
              "held % drag back set slot % / material %, expected below %",
              METALS_CONTROL_NAMES[control], gui.numeric[index], scene.controls.values[control], held);
        array_free(pixels);
        metals_gui_apply_events(gui, *scene.controls, .[metals_gui_pointer(.UP, move_x, y)]);
    }

    // Zero width through the pane (relief untouched), then zero relief
    // through the pane (width restored): the two frames stay independent.
    scene.controls = defaults;
    base := metals_gui_render_at(instance, device, scene, frame, gui);
    defer array_free(base);

    width_rect := gui.numeric_rects[METALS_SCRATCH_WIDTH - METALS_SCRATCH_SCALE];
    wy := width_rect.y + width_rect.h / 2;
    metals_gui_apply_events(gui, *scene.controls, .[metals_gui_pointer(.DOWN, width_rect.x, wy)]);
    width_zero := metals_gui_render_at(instance, device, scene, frame, gui);
    defer array_free(width_zero);
    check(checks, failures, scene.controls.values[METALS_SCRATCH_WIDTH] == 0 &&
                            scene.controls.values[METALS_RELIEF] == defaults.values[METALS_RELIEF],
          "pane width-to-zero set width % and relief %",
          scene.controls.values[METALS_SCRATCH_WIDTH], scene.controls.values[METALS_RELIEF]);
    metals_gui_apply_events(gui, *scene.controls, .[metals_gui_pointer(.UP, width_rect.x, wy)]);

    scene.controls = defaults;
    pixels := metals_gui_render_at(instance, device, scene, frame, gui);
    array_free(pixels);
    relief_rect := gui.numeric_rects[METALS_RELIEF - METALS_SCRATCH_SCALE];
    ry := relief_rect.y + relief_rect.h / 2;
    metals_gui_apply_events(gui, *scene.controls, .[metals_gui_pointer(.DOWN, relief_rect.x, ry)]);
    relief_zero := metals_gui_render_at(instance, device, scene, frame, gui);
    defer array_free(relief_zero);
    check(checks, failures, scene.controls.values[METALS_RELIEF] == 0 &&
                            scene.controls.values[METALS_SCRATCH_WIDTH] == defaults.values[METALS_SCRATCH_WIDTH],
          "pane relief-to-zero set relief % and width %",
          scene.controls.values[METALS_RELIEF], scene.controls.values[METALS_SCRATCH_WIDTH]);
    metals_gui_apply_events(gui, *scene.controls, .[metals_gui_pointer(.UP, relief_rect.x, ry)]);
    independent := metals_gui_pane_diff(width_zero, relief_zero, METALS_GUI_W, METALS_GUI_H, gui.pane_rect, false);
    check(checks, failures, independent > 20,
          "width-zero and relief-zero pane frames differ at only % pixels outside the pane", independent);
}

metals_gui_format_checks :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                             scene: *Metals_Scene, frame: *Metals_Frame, gui: *Metals_Gui,
                             checks: *s64, failures: *s64) {
    scene.controls = default_metals_controls();
    #if tgpu.LEDGER_DEBUG {
        ledger_before := tgpu.rootLiveCount(root);
    }

    old_scene_pipeline := scene.pipeline.pipeline;
    old_ui_pipeline := gui.renderer.pipeline.pipeline;
    failed := metals_gui_rebuild_checked(instance, device, root, scene, gui, .Depth24Plus);
    check(checks, failures, !failed && scene.format == SMOKE_FORMAT &&
                            scene.pipeline.pipeline == old_scene_pipeline &&
                            gui.renderer.format == SMOKE_FORMAT &&
                            gui.renderer.pipeline.pipeline == old_ui_pipeline,
          "failed combined rebuild replaced a live pipeline or format");
    pixels := metals_gui_render_at(instance, device, scene, frame, gui);
    check(checks, failures, pixels.count == cast(s64) METALS_GUI_W * METALS_GUI_H * 4,
          "pane frame after failed rebuild has % bytes", pixels.count);
    array_free(pixels);

    rebuilt := metals_gui_rebuild_checked(instance, device, root, scene, gui, .BGRA8Unorm);
    check(checks, failures, rebuilt && scene.format == .BGRA8Unorm &&
                            gui.renderer.format == .BGRA8Unorm,
          "combined rebuild to BGRA8Unorm failed");
    rebuilt = metals_gui_rebuild_checked(instance, device, root, scene, gui, SMOKE_FORMAT);
    check(checks, failures, rebuilt && scene.format == SMOKE_FORMAT &&
                            gui.renderer.format == SMOKE_FORMAT,
          "combined rebuild back to RGBA8Unorm failed");
    pixels = metals_gui_render_at(instance, device, scene, frame, gui);
    check(checks, failures, pixels.count == cast(s64) METALS_GUI_W * METALS_GUI_H * 4,
          "pane frame after format round trip has % bytes", pixels.count);
    array_free(pixels);

    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root) == ledger_before,
              "combined rebuilds left % live records, expected %",
              tgpu.rootLiveCount(root), ledger_before);
    }
}

metals_gui_small_checks :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                            scene: *Metals_Scene, gui: *Metals_Gui,
                            checks: *s64, failures: *s64) {
    scene.controls = default_metals_controls();

    small: Metals_Frame;
    defer release_metals_frame(*small);
    wgpuDevicePushErrorScope(device, .Validation);
    small_ok := false;
    small, small_ok = make_metals_frame(root, METALS_GUI_SMALL_W, METALS_GUI_SMALL_H);
    small_error, small_message := webgpu_pop_error_scope(instance, device);
    check(checks, failures, small_ok && small_error == .NoError,
          "small pane target creation failed: % %", small_error, small_message);
    if !small_ok || small_error != .NoError return;

    pixels := metals_gui_render_at(instance, device, scene, *small, gui);
    defer array_free(pixels);
    check(checks, failures, pixels.count == cast(s64) METALS_GUI_SMALL_W * METALS_GUI_SMALL_H * 4 &&
                            gui.pane_rect.h <= METALS_GUI_SMALL_H - 8 &&
                            gui.pane_rect.x + gui.pane_rect.w <= METALS_GUI_SMALL_W,
          "small pane rect % does not fit a % x % frame (% bytes)",
          gui.pane_rect, METALS_GUI_SMALL_W, METALS_GUI_SMALL_H, pixels.count);

    pane := gui.pane_rect;
    swatch := gui.scratch_row.swatch_rect;
    check(checks, failures, swatch.w > 0 && swatch.x + swatch.w <= pane.x + pane.w,
          "RGB row does not fit the narrow pane: swatch %, pane %", swatch, pane);
    cx := pane.x + pane.w / 2;
    cy := pane.y + pane.h / 2;
    metals_gui_apply_events(gui, *scene.controls,
                            .[metals_gui_pointer(.WHEEL, cx, cy, 24)]);
    wheel_pixels := metals_gui_render_at(instance, device, scene, *small, gui);
    defer array_free(wheel_pixels);
    prior := metals_gui_activate(gui);
    container := Mu.get_container(METALS_GUI_PANE_NAME);
    scrolled := container.scroll.y;
    content_h := container.content_size.y;
    context.mu_ctx = prior;
    check(checks, failures, content_h > pane.h && scrolled > 0,
          "wheel over the small pane scrolled % with content % vs pane %", scrolled, content_h, pane.h);

    // Zero extent suspends without evaluating or writing Steel.
    writes_before := scene.stats.steel_writes;
    outcome := metals_render_frame(scene, *small.depth, gui, 0, 0, SMOKE_TIME);
    check(checks, failures, outcome == .Skipped && scene.stats.steel_writes == writes_before,
          "zero-extent frame gave % with % Steel writes", outcome,
          scene.stats.steel_writes - writes_before);
}

near_float :: (value, expected, tolerance: float) -> bool {
    return abs(value - expected) <= tolerance;
}

Test_Files :: #import "Extensions/File";

// Exercise the real button without reading or replacing a user's preset.
metals_save_checks :: (gui: *Metals_Gui, checks: *s64, failures: *s64) {
    cwd := get_working_directory();
    defer free(cwd);
    folder, problem := Test_Files.make_temp_dir("metals-save-");
    if Test_Files.failed(problem) {
        check(checks, failures, false, "could not create temporary settings directory");
        return;
    }
    defer Test_Files.remove_temp_dir(*folder);
    if !cwd || !set_working_directory(folder.path) {
        check(checks, failures, false, "could not enter temporary settings directory");
        return;
    }
    defer set_working_directory(cwd);

    controls := default_metals_controls();
    controls.values[METALS_BASE_R] = 0.1234567;
    controls.values[METALS_RELIEF] = 0.0075;
    r := gui.save_rect;
    x := r.x + r.w / 2;
    y := r.y + r.h / 2;
    metals_gui_apply_events(gui, *controls, .[
        metals_gui_pointer(.DOWN, x, y), metals_gui_pointer(.UP, x, y),
    ]);
    loaded := default_metals_controls();
    loaded.selected = METALS_RELIEF;
    check(checks, failures, gui.save_status == "Saved" && metals_load_settings(*loaded),
          "Save button did not persist settings");
    check(checks, failures, loaded.selected == METALS_RELIEF, "load changed keyboard selection");
    for value, i: controls.values {
        check(checks, failures, loaded.values[i] == value, "material % failed round trip", i);
    }

    bad := metals_settings(*controls);
    bad.baseColor[0] = 0.9;
    bad.shininess = 999;
    text := Json.to_json(bad);
    defer free(text);
    for invalid: string.["{", "{}", text] {
        check(checks, failures, !metals_decode_settings(*loaded, invalid) &&
              loaded.values[METALS_BASE_R] == controls.values[METALS_BASE_R],
              "invalid settings changed the material");
    }

    path := "nested/settings/test.json";
    for body: string.["{\"name\":\"café\"}", "{}", ""] {
        wrote := mui.post_json(path, body);
        actual, ok := read_entire_file(path, log_errors = false);
        defer free(actual);
        check(checks, failures, wrote && ok && actual == body, "incorrect bytes in %", path);
    }
    for invalid: string.["", "/file", "../file", "a/../b", "a//b", "a/", "a\\b", "c:file", "a\0b", "material.json/file"] {
        check(checks, failures, !mui.post_json(invalid, "{}"), "accepted invalid path %", invalid);
    }
}
