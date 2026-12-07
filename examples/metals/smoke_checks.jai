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
    png := encode_png(image);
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

near_float :: (value, expected, tolerance: float) -> bool {
    return abs(value - expected) <= tolerance;
}
