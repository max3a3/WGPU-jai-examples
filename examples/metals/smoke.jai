// Headless Metals checks: deterministic offscreen frames, independent width/relief controls, a second
// pose/material, resized depth, reflected-pipeline rebuild and the memory-debugger leak report.
#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "File";
#import "Math";
#import "Extensions/WebGPU";
#import "Extensions/Image";
support :: #import "Example_Support";
tgpu :: #import "T_WGPU";
#load "metals.jai";
#load "gui.jai";
#load "smoke_support.jai";
#load "smoke_checks.jai";

SMOKE_WIDTH :: 320;
SMOKE_HEIGHT :: 200;
SMOKE_TIME :: 1.25;
SMOKE_ALT_TIME :: 3.25;

main :: () {
    result := smoke_main();
    report := make_leak_report();
    count, bytes: s64;
    for summary: report.sorted_summaries {
        count += summary.count;
        bytes += summary.bytes;
    }
    if count != 0 {
        log_leak_report(report);
        if result == 0 result = 1;
    }
    print("metals smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);
    if result != 0 exit(result);
}

smoke_main :: () -> s32 {
    args := get_command_line_arguments();
    defer free(args.data);
    png_path: string;
    index := 1;
    while index < args.count {
        if args[index] == "--png" && index + 1 < args.count {
            png_path = args[index + 1];
            index += 2;
        } else {
            print("usage: metals_smoke [--png PATH]\n");
            return 2;
        }
    }
    if !run_smoke(png_path) return 1;
    return 0;
}

run_smoke :: (png_path: string) -> bool {
    checks, failures: s64;
    metals_cpu_checks(*checks, *failures);

    instance := wgpuCreateInstance(null);
    if !instance {
        log_error("metals smoke: could not create a WebGPU instance");
        return false;
    }
    defer wgpuInstanceRelease(instance);

    adapter := webgpu_request_adapter(instance);
    if !adapter {
        log_error("metals smoke: no GPU adapter");
        return false;
    }
    defer wgpuAdapterRelease(adapter);

    device := support.request_device(instance, adapter);
    if !device {
        log_error("metals smoke: could not create a device");
        return false;
    }
    defer wgpuDeviceRelease(device);

    root, root_ok := tgpu.initFromDevice(device);
    if !root_ok return false;
    defer tgpu.destroy(*root);

    // Scene creation includes one owned file reflection, native compilation, reflected layouts,
    // uniforms, groups and indexed-state binding. Setup and smoke draws stay scoped.
    scene, scene_ok := create_metals_scene_checked(instance, device, *root, SMOKE_FORMAT, default_metals_controls());
    defer release_metals_scene(*scene);
    frame: Metals_Frame;
    defer release_metals_frame(*frame);
    frame_ok := false;
    frame_error: WGPUErrorType;
    frame_message: string;
    if scene_ok {
        scene.stats.validation_scopes += 1;
        wgpuDevicePushErrorScope(device, .Validation);
        frame, frame_ok = make_metals_frame(*root, SMOKE_WIDTH, SMOKE_HEIGHT);
        frame_error, frame_message = webgpu_pop_error_scope(instance, device);
    }

    check(*checks, *failures, scene_ok, "the reflected scene could not be created");
    check(*checks, *failures, frame_ok && frame_error == .NoError,
          "could not create the 320 x 200 offscreen targets: % %", frame_error, frame_message);
    if !scene_ok || !frame_ok || frame_error != .NoError {
        print("metals smoke: % checks, % failed\n", checks, failures);
        return false;
    }
    check(*checks, *failures, scene.vertex_count == METALS_EXPECTED_VERTICES &&
                           scene.index_count == METALS_EXPECTED_INDICES &&
                           scene.index_buffer.index_format == .Uint16,
          "the indexed sphere upload has the wrong counts or index format");
    check(*checks, *failures, scene.pipeline.pipeline != null && scene.pipeline.has_depth &&
                           scene.pipeline.depth_format == METALS_DEPTH_FORMAT &&
                           scene.pipeline.sample_count == 1 && scene.pipeline.color_format == SMOKE_FORMAT,
          "the reflected pipeline has the wrong colour, depth or sample state");
    group0, found0 := tgpu.reflectedBindGroup(scene.groups, 0);
    group1, found1 := tgpu.reflectedBindGroup(scene.groups, 1);
    check(*checks, *failures, scene.groups.count == 2 && found0 && found1 &&
                           group0.group_record >= 0 && group1.group_record >= 0,
          "the two reflected bind groups were not created");

    #if tgpu.LEDGER_DEBUG {
        stable_count := tgpu.rootLiveCount(*root);
    }

    baseline := metals_render_at(instance, device, *scene, *frame, SMOKE_TIME);
    defer array_free(baseline);
    metals_frame_checks(baseline, SMOKE_WIDTH, SMOKE_HEIGHT, *checks, *failures);
    if png_path.count metals_write_png(*checks, *failures, png_path, baseline, SMOKE_WIDTH, SMOKE_HEIGHT);

    scene_writes_before := scene.stats.scene_writes;
    steel_writes_before := scene.stats.steel_writes;
    repeated := metals_render_at(instance, device, *scene, *frame, SMOKE_TIME);
    defer array_free(repeated);
    check(*checks, *failures, scene.stats.scene_writes == scene_writes_before + 1 &&
                           scene.stats.steel_writes == steel_writes_before,
          "an unchanged frame performed % scene and % steel writes instead of one and zero",
          scene.stats.scene_writes - scene_writes_before,
          scene.stats.steel_writes - steel_writes_before);
    deterministic := metals_compare_frames(baseline, repeated, SMOKE_WIDTH, SMOKE_HEIGHT, 0);
    check(*checks, *failures, deterministic.changed_covered == 0 && deterministic.background_changed == 0,
          "repeating the fixed frame changed % sphere pixels and % background pixels",
          deterministic.changed_covered, deterministic.background_changed);

    defaults := scene.controls;

    // Width zero removes the scratch height/colour pattern without changing relief.
    scene.controls = defaults;
    metals_select_control(*scene.controls, METALS_SCRATCH_WIDTH);
    for _: 0..11 metals_adjust_selected(*scene.controls, -1);
    steel_writes_before = scene.stats.steel_writes;
    steel_bytes_before := scene.stats.steel_write_bytes;
    width_zero := metals_render_at(instance, device, *scene, *frame, SMOKE_TIME);
    defer array_free(width_zero);
    check(*checks, *failures, scene.stats.steel_writes == steel_writes_before + 1 &&
                           scene.stats.steel_write_bytes == steel_bytes_before + 80,
          "a material edit performed % steel writes and % bytes instead of one and 80",
          scene.stats.steel_writes - steel_writes_before,
          scene.stats.steel_write_bytes - steel_bytes_before);
    width_change := metals_compare_frames(baseline, width_zero, SMOKE_WIDTH, SMOKE_HEIGHT, 2);
    check(*checks, *failures, width_change.changed_covered > 20 && width_change.background_changed == 0,
          "width zero changed % sphere pixels and % background pixels",
          width_change.changed_covered, width_change.background_changed);

    // Relief zero keeps scratch colour but removes normal perturbation; width remains nonzero. A
    // stronger nonzero relief makes this independent image check tolerant across drivers.
    scene.controls = defaults;
    scene.controls.values[METALS_RELIEF] = 0.006;
    relief_active := metals_render_at(instance, device, *scene, *frame, SMOKE_TIME);
    defer array_free(relief_active);
    scene.controls.values[METALS_RELIEF] = 0;
    relief_zero := metals_render_at(instance, device, *scene, *frame, SMOKE_TIME);
    defer array_free(relief_zero);
    relief_change := metals_compare_frames(relief_active, relief_zero, SMOKE_WIDTH, SMOKE_HEIGHT, 2);
    independent := metals_compare_frames(width_zero, relief_zero, SMOKE_WIDTH, SMOKE_HEIGHT, 2);
    check(*checks, *failures, relief_change.changed_covered > 20 && relief_change.background_changed == 0,
          "relief zero changed % sphere pixels and % background pixels",
          relief_change.changed_covered, relief_change.background_changed);
    check(*checks, *failures, independent.changed_covered > 20 && independent.background_changed == 0,
          "width-zero and relief-zero frames differ at only % sphere pixels", independent.changed_covered);

    // A second fixed pose and material must change the sphere while leaving the clear background
    // byte-identical. These are image checks, not a cross-driver hash.
    scene.controls = defaults;
    scene.controls.values[METALS_BASE_R] = 0.18;
    scene.controls.values[METALS_BASE_G] = 0.42;
    scene.controls.values[METALS_BASE_B] = 0.68;
    scene.controls.values[METALS_SCRATCH_R] = 0.85;
    scene.controls.values[METALS_SCRATCH_G] = 0.32;
    scene.controls.values[METALS_SCRATCH_B] = 0.12;
    scene.controls.values[METALS_SCRATCH_SCALE] = 55;
    scene.controls.values[METALS_SCRATCH_WIDTH] = 0.1;
    scene.controls.values[METALS_SPECULAR] = 1.25;
    scene.controls.values[METALS_SHININESS] = 64;
    scene.controls.values[METALS_RELIEF] = 0.004;
    alternate := metals_render_at(instance, device, *scene, *frame, SMOKE_ALT_TIME);
    defer array_free(alternate);
    alternate_change := metals_compare_frames(baseline, alternate, SMOKE_WIDTH, SMOKE_HEIGHT, 3);
    check(*checks, *failures, alternate_change.changed_covered > 500 && alternate_change.background_changed == 0,
          "alternate pose/material changed % sphere pixels and % background pixels",
          alternate_change.changed_covered, alternate_change.background_changed);

    #if tgpu.LEDGER_DEBUG {
        check(*checks, *failures, tgpu.rootLiveCount(*root) == stable_count,
              "rendering changed the live ledger count from % to %", stable_count, tgpu.rootLiveCount(*root));
    }

    // Resize both attachments through the shared depth recreation helper and draw again.
    scene.controls = defaults;
    scene.stats.validation_scopes += 1;
    wgpuDevicePushErrorScope(device, .Validation);
    resized_ok := resize_metals_frame(*root, *frame, 256, 256);
    resize_error, resize_message := webgpu_pop_error_scope(instance, device);
    check(*checks, *failures, resized_ok && resize_error == .NoError,
          "resized targets failed: % %", resize_error, resize_message);
    if !resized_ok || resize_error != .NoError {
        print("metals smoke: % checks, % failed\n", checks, failures);
        return false;
    }

    resized := metals_render_at(instance, device, *scene, *frame, SMOKE_TIME);
    defer array_free(resized);
    metals_frame_checks(resized, 256, 256, *checks, *failures);
    #if tgpu.LEDGER_DEBUG {
        check(*checks, *failures, tgpu.rootLiveCount(*root) == stable_count,
              "depth/color recreation changed the live ledger count from % to %",
              stable_count, tgpu.rootLiveCount(*root));
    }

    metals_gui_checks(instance, device, *root, *scene, *checks, *failures);

    metals_pipeline_rebuild_checks(instance, device, *root, *scene, *checks, *failures);
    #if tgpu.LEDGER_DEBUG {
        check(*checks, *failures, tgpu.rootLiveCount(*root) == stable_count,
              "pipeline rebuilds left % live records, expected %", tgpu.rootLiveCount(*root), stable_count);
    }

    print("metals smoke: % checks, % failed\n", checks, failures);
    print("metals smoke stats: shader files %/parse %, scene writes %/bytes %, steel writes %/bytes %, scopes %, draws %/submits %/presents %\n",
          scene.stats.shader_files_loaded, scene.stats.shader_parses,
          scene.stats.scene_writes, scene.stats.scene_write_bytes,
          scene.stats.steel_writes, scene.stats.steel_write_bytes,
          scene.stats.validation_scopes, scene.stats.draw_calls,
          scene.stats.submissions, scene.stats.presents);
    return failures == 0;
}

metals_render_at :: (instance: WGPUInstance, device: WGPUDevice, scene: *Metals_Scene,
                     frame: *Metals_Frame, time_seconds: float) -> [] u8 {
    if !write_metals_frame(scene, frame.width, frame.height, time_seconds) {
        log_error("metals smoke: uniform write failed");
        return .[];
    }
    root := scene.scene_uniform.buffer.root;
    return metals_smoke_render(instance, device, root, scene, frame);
}

check :: (checks: *s64, failures: *s64, ok: bool, message: string, args: ..Any) {
    checks.* += 1;
    if ok return;
    failures.* += 1;
    print("FAIL: %\n", tprint(message, ..args));
}
