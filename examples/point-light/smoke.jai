// Offscreen point-light checks: CPU scene math, the lit frame with its marker, animation,
// depth occlusion of the marker, the six shadow faces with PCF, validation rejections, resource
// lifetime stability and target recreation.
//
// Build with:
//   jaic -import_dir modules examples/point-light/smoke.jai -exe point_light_smoke
#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "File";
#import "Math";
#import "Extensions/WebGPU";
#import "Extensions/Image";
tgpu :: #import "T_WGPU";
#load "point_light.jai";
#load "pipelines.jai";
#load "frame.jai";
#load "smoke_support.jai";
#load "smoke_checks.jai";
#load "smoke_fixture.jai";
#load "smoke_rejections.jai";
#load "smoke_constants.jai";

SMOKE_SHADOW_SIZE :: 256;

SMOKE_MARKER_RGB :: s32.[255, 255, 128];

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
    print("point light smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);
    if result != 0 exit(result);
}

smoke_main :: () -> s32 {
    args := get_command_line_arguments();
    defer free(args.data);
    png_path: string;
    capture_prefix: string;
    shadow_size: s32 = SMOKE_SHADOW_SIZE;

    index := 1;

    while index < args.count {
        if args[index] == "--png" && index + 1 < args.count {
            png_path = args[index + 1];
            index += 2;
        } else if args[index] == "--capture" && index + 1 < args.count {
            capture_prefix = args[index + 1];
            index += 2;
        } else if args[index] == "--shadow" && index + 1 < args.count {
            shadow_size = cast(s32) string_to_int(args[index + 1]);
            index += 2;
        } else {
            print("usage: point_light_smoke [--png PATH] [--capture PREFIX] [--shadow SIZE]\n");
            return 2;
        }
    }

    if !run_smoke(png_path, capture_prefix, shadow_size) return 1;
    return 0;
}

run_smoke :: (png_path, capture_prefix: string, shadow_size: s32) -> bool {
    checks, failures: s64;

    point_light_cpu_checks(*checks, *failures);

    instance := wgpuCreateInstance(null);

    if !instance {
        log_error("point light smoke: could not create a WebGPU instance");
        return false;
    }

    defer wgpuInstanceRelease(instance);

    adapter := webgpu_request_adapter(instance);

    if !adapter {
        log_error("point light smoke: no GPU adapter");
        return false;
    }

    defer wgpuAdapterRelease(adapter);

    device := webgpu_request_device(instance, adapter);

    if !device {
        log_error("point light smoke: could not create a device");
        return false;
    }

    defer wgpuDeviceRelease(device);

    root, root_ok := tgpu.initFromDevice(device);

    if !root_ok return false;

    defer tgpu.destroy(*root);

    // Scene, targets and pipelines under one validation scope, so a descriptor, layout or depth
    // mistake surfaces before the first draw.
    wgpuDevicePushErrorScope(device, .Validation);

    scene: Point_Light_Scene;
    frame: Point_Light_Frame;
    scene_ok := false;
    frame_ok := false;
    pipelines_ok := false;

    scene, scene_ok = create_point_light_scene(*root, SMOKE_FORMAT, shadow_size,
                                               POINT_LIGHT_SHADOW_FAR, POINT_LIGHT_PCF_SAMPLES);

    if scene_ok {
        frame, frame_ok = make_point_light_frame(*root, 320, 200);

        if frame_ok pipelines_ok = create_point_light_pipelines(*root, *scene);
    }

    error_type, message := webgpu_pop_error_scope(instance, device);

    check(*checks, *failures, scene_ok && error_type == .NoError,
          "scene creation failed: % %", error_type, message);
    check(*checks, *failures, frame_ok, "could not create the 320 x 200 targets");
    check(*checks, *failures, pipelines_ok && scene.scene_pipeline.pipeline != null &&
                               scene.shadow_pipeline.pipeline != null &&
                               scene.marker_pipeline.pipeline != null,
          "pipeline creation failed");

    if !scene_ok || !frame_ok || !pipelines_ok || scene.scene_pipeline.pipeline == null ||
       scene.shadow_pipeline.pipeline == null || scene.marker_pipeline.pipeline == null ||
       error_type != .NoError {
        print("point light smoke: % checks, % failed\n", checks, failures);
        return false;
    }

    defer release_point_light_frame(*frame);

    check(*checks, *failures, scene.shadow_pipeline.depth_only &&
                               scene.shadow_pipeline.sample_count == 1,
          "the shadow pipeline is not depth-only at one sample");
    check(*checks, *failures, scene.scene_pipeline.sample_count == POINT_LIGHT_SAMPLE_COUNT &&
                               scene.marker_pipeline.sample_count == POINT_LIGHT_SAMPLE_COUNT,
          "the colour pipelines are not 4x multisampled");
    check(*checks, *failures, frame.targets.msaa.sample_count == POINT_LIGHT_SAMPLE_COUNT &&
                               frame.targets.depth.sample_count == POINT_LIGHT_SAMPLE_COUNT,
          "the MSAA targets are not 4x multisampled");
    check(*checks, *failures, scene.shadow_texture.layers == 6 &&
                               scene.shadow_face_views[5].dimension == ._2D &&
                               scene.shadow_cube_view.dimension == .Cube,
          "the shadow cube does not have six face views and one cube view");

    if !write_point_light_camera(*root, *scene, 320.0 / 200.0) return false;
    if !write_point_light_instances(*root, *scene, 0.0) return false;

    baseline := smoke_render(instance, device, *root, *scene, *frame);
    defer array_free(baseline);

    check(*checks, *failures, baseline.count == 320 * 200 * 4, "the baseline frame has % bytes",
          baseline.count);

    if baseline.count != 320 * 200 * 4 {
        print("point light smoke: % checks, % failed\n", checks, failures);
        return false;
    }

    corner := pixel_at(baseline, 320, 2, 2);
    check(*checks, *failures, pixel_matches(corner, SMOKE_CLEAR, 2),
          "the corner is (%, %, %, %), expected black", corner[0], corner[1], corner[2],
          corner[3]);

    covered := covered_pixels(baseline);
    check(*checks, *failures, covered > 2000, "the scene covers only % pixels", covered);
    check(*checks, *failures, has_warm_pixel(baseline), "the scene has no lit warm pixels");

    // The light marker is a small yellow cube at the light's position.
    view_projection := point_light_camera_data(scene.camera_control).view_projection;
    light := point_light_position();
    marker_point := project_to_pixel(view_projection, light, 320, 200);
    marker_visible := has_colour_near(baseline, 320, 200, marker_point[0], marker_point[1], 4,
                                      SMOKE_MARKER_RGB, 40);

    check(*checks, *failures, marker_visible, "the light marker is not visible at %", marker_point);

    if png_path.count {
        image := Image.{ width = 320, height = 200, format = .RGBA8, pixels = baseline };
        png := encode_png(image);
        defer array_free(png);
        check(*checks, *failures, write_entire_file(png_path, png.data, png.count),
              "could not write %", png_path);
    }

    // The animation moves the orbiting cubes; restoring time 0 reproduces the frame.
    if !write_point_light_instances(*root, *scene, 2.5) return false;

    later := smoke_render(instance, device, *root, *scene, *frame);
    defer array_free(later);

    check(*checks, *failures, later.count == baseline.count &&
                               frames_differ(baseline, later, 2) > 0,
          "the animation did not change the frame");

    if !write_point_light_instances(*root, *scene, 0.0) return false;

    restored := smoke_render(instance, device, *root, *scene, *frame);
    defer array_free(restored);

    check(*checks, *failures, restored.count == baseline.count &&
                               frames_differ(baseline, restored, 0) == 0,
          "restoring time 0 changed the frame");

    // Deterministic frames for the TypeScript comparison: time 0, time 2.5 and time 0 after the
    // fixed orbit delta used by the harness.
    if capture_prefix.count {
        if !write_smoke_png(tprint("%-0.png", capture_prefix), baseline) return false;
        if !write_smoke_png(tprint("%-25.png", capture_prefix), later) return false;

        saved_camera := scene.camera_control;
        point_light_camera_support.orbit_drag(*scene.camera_control, 40, 15);
        if !write_point_light_camera(*root, *scene, 320.0 / 200.0) return false;

        orbit_pixels := smoke_render(instance, device, *root, *scene, *frame);
        defer array_free(orbit_pixels);

        if !write_smoke_png(tprint("%-orbit.png", capture_prefix), orbit_pixels) return false;

        scene.camera_control = saved_camera;
        if !write_point_light_camera(*root, *scene, 320.0 / 200.0) return false;
    }

    // The final-only resolve must produce the same image as the reference's two-resolve route.
    two_resolve := smoke_render(instance, device, *root, *scene, *frame, single_resolve = false);
    defer array_free(two_resolve);

    check(*checks, *failures, two_resolve.count == baseline.count &&
                               frames_differ(baseline, two_resolve, 0) == 0,
          "the final-only resolve differs from the two-resolve frame");

    // Depth occlusion: a box between the eye and the light hides the marker.
    if marker_visible {
        eye := point_light_camera_support.orbit_eye(scene.camera_control);
        occluder := multiply(translation(eye + (light - eye) * 0.8), scaling(xyz(3, 3, 3)));
        scene.instances[0] = point_light_instance(occluder);

        if !tgpu.write(*root, scene.instance_buffer, scene.instances) return false;

        hidden := smoke_render(instance, device, *root, *scene, *frame);
        defer array_free(hidden);

        check(*checks, *failures, hidden.count == baseline.count &&
                                   !has_colour_near(hidden, 320, 200, marker_point[0],
                                                    marker_point[1], 4, SMOKE_MARKER_RGB, 40),
              "the marker was not occluded by the box in front of it");
        check(*checks, *failures, covered_pixels(hidden) > 2000,
              "the final-only resolve did not produce an image with the marker occluded");

        if !write_point_light_instances(*root, *scene, 0.0) return false;
    }

    // Six faces with their controls and the PCF penumbra.
    if !smoke_shadow_faces(instance, device, *root, *scene, *frame, *checks, *failures) return false;

    if !write_point_light_camera(*root, *scene, 320.0 / 200.0) return false;
    if !write_point_light_instances(*root, *scene, 0.0) return false;

    // Rendering must not change the ledger.
    #if tgpu.LEDGER_DEBUG {
        stable := tgpu.rootLiveCount(*root);
    }

    after := smoke_render(instance, device, *root, *scene, *frame);
    defer array_free(after);

    #if tgpu.LEDGER_DEBUG {
        check(*checks, *failures, tgpu.rootLiveCount(*root) == stable,
              "rendering changed the live record count from % to %", stable,
              tgpu.rootLiveCount(*root));
    }

    // A new drawable size recreates only the MSAA targets.
    release_point_light_frame(*frame);
    frame, frame_ok = make_point_light_frame(*root, 240, 150);

    check(*checks, *failures, frame_ok, "could not recreate the 240 x 150 targets");

    if !frame_ok return false;

    if !write_point_light_camera(*root, *scene, 240.0 / 150.0) return false;

    resized := smoke_render(instance, device, *root, *scene, *frame);
    defer array_free(resized);

    check(*checks, *failures, resized.count == 240 * 150 * 4, "the resized frame has % bytes",
          resized.count);

    #if tgpu.LEDGER_DEBUG {
        check(*checks, *failures, tgpu.rootLiveCount(*root) == stable,
              "recreating the targets changed the live record count from % to %", stable,
              tgpu.rootLiveCount(*root));
    }

    smoke_pipeline_rebuild(*root, *scene, *checks, *failures);

    if !smoke_pipeline_constants(instance, device, *root, *scene, *frame, *checks, *failures) {
        return false;
    }

    // These create and release their own resources, so they run after the ledger checks.
    smoke_rejection_checks(instance, device, *root, *scene, *frame, *checks, *failures);

    print("point light smoke: % checks, % failed\n", checks, failures);

    return failures == 0;
}

#scope_file

// Writes one 320 x 200 RGBA frame as a PNG.
write_smoke_png :: (path: string, pixels: [] u8) -> bool {
    if pixels.count != 320 * 200 * 4 {
        log_error("point light smoke: % has % bytes, not a 320 x 200 RGBA frame", path, pixels.count);
        return false;
    }

    image := Image.{ width = 320, height = 200, format = .RGBA8, pixels = pixels };
    png := encode_png(image);
    defer array_free(png);

    return write_entire_file(path, png.data, png.count);
}
