// Offscreen phong-reflection checks: the CPU loader, the camera and lighting defaults, the lit
// teapot frame, the directional-light contribution, depth occlusion in a controlled fixture, and
// depth-target recreation.
//
// The asset is read through the executable-relative lookup: from the repository root there is no
// `assets/phong/teapot.obj`, so `load_asset` has to find it beside this executable. Build with:
//   jaic -import_dir modules examples/phong-reflection/smoke.jai -exe phong_smoke
#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "File";
#import "Math";
#import "Extensions/WebGPU";
#import "Extensions/Image";
tgpu :: #import "T_WGPU";
#load "phong.jai";
#load "smoke_support.jai";
#load "smoke_checks.jai";

BACKGROUND_RGB :: s32.[28, 28, 28];
AMBIENT_RGB :: s32.[128, 89, 0];
DIM_AMBIENT_RGB :: s32.[64, 45, 0];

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
    print("phong smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);
    if result != 0 exit(result);
}

smoke_main :: () -> s32 {
    args := get_command_line_arguments();
    defer free(args.data);
    png_path: string;
    orbit_png_path: string;

    index := 1;

    while index < args.count {
        if args[index] == "--png" && index + 1 < args.count {
            png_path = args[index + 1];
            index += 2;
        } else if args[index] == "--png-orbit" && index + 1 < args.count {
            orbit_png_path = args[index + 1];
            index += 2;
        } else {
            print("usage: phong_smoke [--png PATH] [--png-orbit PATH]\n");
            return 2;
        }
    }

    if !run_smoke(png_path, orbit_png_path) return 1;
    return 0;
}

run_smoke :: (png_path, orbit_png_path: string) -> bool {
    checks, failures: s64;

    if !smoke_model_checks(*checks, *failures) {
        print("phong smoke: % checks, % failed\n", checks, failures);
        return false;
    }

    instance := wgpuCreateInstance(null);

    if !instance {
        log_error("phong smoke: could not create a WebGPU instance");
        return false;
    }

    defer wgpuInstanceRelease(instance);

    adapter := webgpu_request_adapter(instance);

    if !adapter {
        log_error("phong smoke: no GPU adapter");
        return false;
    }

    defer wgpuAdapterRelease(adapter);

    device := webgpu_request_device(instance, adapter);

    if !device {
        log_error("phong smoke: could not create a device");
        return false;
    }

    defer wgpuDeviceRelease(device);

    root, root_ok := tgpu.initFromDevice(device);

    if !root_ok return false;

    defer tgpu.destroy(*root);

    // Scene, targets, pipeline and the fixture are created inside one validation scope, so a
    // declaration, layout, depth-state or attachment mistake surfaces before the first draw.
    wgpuDevicePushErrorScope(device, .Validation);

    scene, scene_ok := create_phong_scene(*root, SMOKE_FORMAT);

    frame: Phong_Frame;
    frame_ok := false;
    main_pipeline: tgpu.Bound_Render_Pipeline;
    ambient_pipeline: tgpu.Bound_Render_Pipeline;
    pipeline_ok := false;
    ambient_ok := false;
    fixture_buffer: tgpu.Buffer;
    fixture_depth_pipeline: tgpu.Bound_Render_Pipeline;
    fixture_flat_pipeline: tgpu.Bound_Render_Pipeline;
    fixture_ok := false;

    if scene_ok {
        frame, frame_ok = make_phong_frame(*root, 320, 200);

        if frame_ok {
            pipeline, created := create_phong_pipeline(*root, *scene);
            pipeline_ok = created;

            if created {
                main_pipeline = pipeline;
                pipeline_ok = use_phong_pipeline(*scene, pipeline);
            }
        }

        ambient, ambient_created := create_phong_ambient_pipeline(*root, *scene);
        ambient_ok = ambient_created;
        if ambient_created ambient_pipeline = ambient;

        fixture_vertices := create_phong_fixture_vertices();
        fixture_buffer, fixture_ok = tgpu.createVertexBuffer(*root, fixture_vertices);

        if fixture_ok {
            depth_pipeline, depth_created := create_phong_fixture_pipeline(*root, SMOKE_FORMAT, true);
            flat_pipeline, flat_created := create_phong_fixture_pipeline(*root, SMOKE_FORMAT, false);

            fixture_depth_pipeline = depth_pipeline;
            fixture_flat_pipeline = flat_pipeline;
            fixture_ok = depth_created && flat_created;
        }
    }

    error_type, message := webgpu_pop_error_scope(instance, device);

    check(*checks, *failures, scene_ok && error_type == .NoError,
          "scene creation failed: % %", error_type, message);
    check(*checks, *failures, frame_ok, "could not create the 320 x 200 targets");
    check(*checks, *failures, pipeline_ok && main_pipeline.pipeline != null,
          "the phong pipeline was not created and bound");
    check(*checks, *failures, ambient_ok && ambient_pipeline.pipeline != null,
          "the ambient-only pipeline was not created");
    check(*checks, *failures, fixture_ok && fixture_depth_pipeline.pipeline != null &&
                               fixture_flat_pipeline.pipeline != null,
          "the depth fixture pipelines were not created");

    if !scene_ok || !frame_ok || !pipeline_ok || !ambient_ok || !fixture_ok ||
       main_pipeline.pipeline == null || ambient_pipeline.pipeline == null ||
       fixture_depth_pipeline.pipeline == null || fixture_flat_pipeline.pipeline == null ||
       error_type != .NoError {
        print("phong smoke: % checks, % failed\n", checks, failures);
        return false;
    }

    defer release_phong_frame(*frame);

    check(*checks, *failures, scene.pipeline.has_depth, "the phong pipeline has no depth state");
    check(*checks, *failures, scene.pipeline.depth_format == PHONG_DEPTH_FORMAT,
          "the phong pipeline has depth format %", scene.pipeline.depth_format);
    check(*checks, *failures, scene.pipeline.sample_count == 1,
          "the phong pipeline has % samples", scene.pipeline.sample_count);

    // The initial camera and the reference lighting defaults.
    eye := phong_camera_support.orbit_eye(scene.camera_control);
    check(*checks, *failures, phong_vec3_close(eye, xyz(-10, 4, -8), 0.001),
          "the camera starts at %, %, %, expected -10, 4, -8", eye.x, eye.y, eye.z);
    check(*checks, *failures, near_float(scene.camera_control.radius, 13.152946, 0.001),
          "the orbit radius is %, expected about 13.15", scene.camera_control.radius);

    smoke_lighting_defaults(*checks, *failures);

    // --- Full lighting --------------------------------------------------------------------------
    if !write_phong_camera(*root, *scene, 320.0 / 200.0) return false;
    if !write_phong_lighting(*root, *scene, initial_lighting()) return false;

    full := phong_smoke_render(instance, device, *root, *scene, *frame);
    defer array_free(full);

    check(*checks, *failures, full.count == 320 * 200 * 4, "the full frame has % bytes", full.count);

    if full.count != 320 * 200 * 4 {
        print("phong smoke: % checks, % failed\n", checks, failures);
        return false;
    }

    corner := pixel_at(full, 320, 2, 2);
    check(*checks, *failures, pixel_matches(corner, BACKGROUND_RGB, 2),
          "the corner is (%, %, %, %), expected the clear colour",
          corner[0], corner[1], corner[2], corner[3]);

    covered, min_brightness, max_brightness := frame_stats(full, 320, 200);
    check(*checks, *failures, covered > 2000, "the teapot covers only % pixels", covered);
    check(*checks, *failures, max_brightness - min_brightness > 60,
          "the lit frame's brightness spans only % to %", min_brightness, max_brightness);

    centre := pixel_at(full, 320, 160, 100);
    check(*checks, *failures, !pixel_matches(centre, BACKGROUND_RGB, 2),
          "the teapot's target does not cover the centre pixel (%, %, %)",
          centre[0], centre[1], centre[2]);

    if png_path.count {
        write_smoke_png(*checks, *failures, png_path, full, 320, 200);
    }

    // --- Orbit changes the frame; restoring the camera reproduces it exactly ----------------------
    original_camera := scene.camera_control;
    phong_camera_support.orbit_drag(*scene.camera_control, 40, 15);

    if !write_phong_camera(*root, *scene, 320.0 / 200.0) return false;

    orbited := phong_smoke_render(instance, device, *root, *scene, *frame);
    defer array_free(orbited);

    check(*checks, *failures, orbited.count == full.count, "the orbited frame has % bytes", orbited.count);

    if orbit_png_path.count && orbited.count == 320 * 200 * 4 {
        write_smoke_png(*checks, *failures, orbit_png_path, orbited, 320, 200);
    }

    if orbited.count == full.count {
        check(*checks, *failures, frames_differ(full, orbited, 0) > 0,
              "orbiting the camera did not change the frame");
    }

    scene.camera_control = original_camera;

    if !write_phong_camera(*root, *scene, 320.0 / 200.0) return false;

    restored := phong_smoke_render(instance, device, *root, *scene, *frame);
    defer array_free(restored);

    check(*checks, *failures, restored.count == full.count, "the restored frame has % bytes", restored.count);

    if restored.count == full.count {
        restored_mismatches := frames_differ(full, restored, 0);

        check(*checks, *failures, restored_mismatches == 0,
              "restoring the camera changed % pixels", restored_mismatches);
    }

    // --- Ambient only, then the full frame again ------------------------------------------------
    if !use_phong_pipeline(*scene, ambient_pipeline) return false;

    dimmed_light := initial_lighting();
    dimmed_light.ambient_strength = 0.25;

    if !write_phong_lighting(*root, *scene, dimmed_light) return false;

    dimmed := phong_smoke_render(instance, device, *root, *scene, *frame);
    defer array_free(dimmed);

    if dimmed.count == full.count {
        dimmed_centre := pixel_at(dimmed, 320, 160, 100);
        check(*checks, *failures, pixel_matches(dimmed_centre, DIM_AMBIENT_RGB, 2),
              "the typed ambient-strength rewrite produced (%, %, %), expected (64, 45, 0)",
              dimmed_centre[0], dimmed_centre[1], dimmed_centre[2]);
    }

    if !write_phong_lighting(*root, *scene, initial_lighting()) return false;

    ambient_pixels := phong_smoke_render(instance, device, *root, *scene, *frame);
    defer array_free(ambient_pixels);

    check(*checks, *failures, ambient_pixels.count == full.count,
          "the ambient frame has % bytes", ambient_pixels.count);

    if ambient_pixels.count == full.count {
        ambient_centre := pixel_at(ambient_pixels, 320, 160, 100);
        check(*checks, *failures, pixel_matches(ambient_centre, AMBIENT_RGB, 2),
              "the ambient-only centre is (%, %, %), expected (128, 89, 0)",
              ambient_centre[0], ambient_centre[1], ambient_centre[2]);

        mask_mismatches: s64;

        for pixel_index: 0..cast(s64) 320 * 200 - 1 {
            base := pixel_index * 4;
            full_covered := !pixel_near(full, base, BACKGROUND_RGB, 2);
            ambient_covered := !pixel_near(ambient_pixels, base, BACKGROUND_RGB, 2);

            if full_covered != ambient_covered mask_mismatches += 1;
        }

        check(*checks, *failures, mask_mismatches == 0,
              "the ambient-only silhouette differs from the full one at % pixels", mask_mismatches);

        brighter: s64;

        for pixel_index: 0..cast(s64) 320 * 200 - 1 {
            base := pixel_index * 4;

            if near(cast(s64) full[base + 1], cast(s64) ambient_pixels[base + 1], 10) &&
               near(cast(s64) full[base], cast(s64) ambient_pixels[base], 10) {
                continue;
            }

            brighter += 1;
        }

        check(*checks, *failures, brighter > 500,
              "the directional light brightened only % pixels over ambient", brighter);
    }

    if !use_phong_pipeline(*scene, main_pipeline) return false;

    // --- Depth fixture --------------------------------------------------------------------------
    outcome := draw_phong_fixture(*root, fixture_depth_pipeline, fixture_buffer, *frame.depth,
                                  frame.color.native_view, true);

    check(*checks, *failures, outcome == .Drawn, "the depth fixture draw failed");

    fixture_pixels := webgpu_read_texture(instance, device, root.queue, frame.color.native_texture,
                                          320, 200);
    defer array_free(fixture_pixels);

    check(*checks, *failures, fixture_pixels.count == 320 * 200 * 4,
          "the depth fixture frame has % bytes", fixture_pixels.count);

    if fixture_pixels.count == 320 * 200 * 4 {
        fixture_centre := pixel_at(fixture_pixels, 320, 160, 100);
        fixture_corner := pixel_at(fixture_pixels, 320, 2, 2);

        check(*checks, *failures, pixel_matches(fixture_centre, s32.[255, 0, 0], 1),
              "depth did not keep the nearer triangle drawn first at the centre (%, %, %)",
              fixture_centre[0], fixture_centre[1], fixture_centre[2]);
        check(*checks, *failures, pixel_matches(fixture_corner, s32.[0, 0, 0], 1),
              "the fixture corner is not the clear colour");
    }

    // Negative control: the same order without depth state lets the far triangle win.
    flat_outcome := draw_phong_fixture(*root, fixture_flat_pipeline, fixture_buffer, *frame.depth,
                                       frame.color.native_view, false);

    check(*checks, *failures, flat_outcome == .Drawn, "the depth-free fixture draw failed");

    flat_pixels := webgpu_read_texture(instance, device, root.queue, frame.color.native_texture,
                                       320, 200);
    defer array_free(flat_pixels);

    check(*checks, *failures, flat_pixels.count == 320 * 200 * 4,
          "the depth-free fixture frame has % bytes", flat_pixels.count);

    if flat_pixels.count == 320 * 200 * 4 {
        flat_centre := pixel_at(flat_pixels, 320, 160, 100);

        check(*checks, *failures, pixel_matches(flat_centre, s32.[0, 255, 0], 1),
              "without depth the far triangle should paint the centre green, got (%, %, %)",
              flat_centre[0], flat_centre[1], flat_centre[2]);
    }

    // --- Depth recreation keeps the ledger stable ------------------------------------------------
    #if tgpu.LEDGER_DEBUG {
        before := tgpu.rootLiveCount(*root);
    }

    check(*checks, *failures, recreate_phong_depth(*root, *frame.depth, 256, 256),
          "could not recreate the depth target");

    #if tgpu.LEDGER_DEBUG {
        after := tgpu.rootLiveCount(*root);
        check(*checks, *failures, after == before,
              "recreating the depth target changed the live record count from % to %", before, after);
    }

    smoke_pipeline_rebuild(*root, *scene, *checks, *failures);

    print("phong smoke: % checks, % failed\n", checks, failures);

    return failures == 0;
}

check :: (checks: *s64, failures: *s64, ok: bool, message: string, args: ..Any) {
    checks.* += 1;

    if ok return;

    failures.* += 1;
    print("FAIL: %\n", tprint(message, ..args));
}
