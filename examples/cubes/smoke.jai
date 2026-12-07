// Offscreen cubes checks: depth-ordered occlusion, draw-order independence, MSAA resolve and the
// matrix conventions. Build with:
//   jaic -import_dir modules examples/cubes/smoke.jai -exe cubes_smoke
#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "File";
#import "Math";
#import "Extensions/WebGPU";
#import "Extensions/Image";
support :: #import "Example_Support";
tgpu :: #import "T_WGPU";
#load "cubes.jai";
#load "smoke_support.jai";

SMOKE_CLEAR :: WGPUColor.{ 0.05, 0.06, 0.07, 1.0 };
RED :: s32.[255, 0, 0];
GREEN :: s32.[0, 255, 0];
BLUE :: s32.[0, 0, 255];
CLEAR_RGB :: s32.[13, 15, 18];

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
    print("cubes smoke memory: % allocations, % bytes leaked\n", count, bytes);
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
            print("usage: cubes_smoke [--png PATH]\n");
            return 2;
        }
    }

    if !run_smoke(png_path) return 1;
    return 0;
}

run_smoke :: (png_path: string) -> bool {
    checks, failures: s64;

    instance := wgpuCreateInstance(null);

    if !instance {
        log_error("cubes smoke: could not create a WebGPU instance");
        return false;
    }

    defer wgpuInstanceRelease(instance);

    adapter := webgpu_request_adapter(instance);

    if !adapter {
        log_error("cubes smoke: no GPU adapter");
        return false;
    }

    defer wgpuAdapterRelease(adapter);

    device := webgpu_request_device(instance, adapter);

    if !device {
        log_error("cubes smoke: could not create a device");
        return false;
    }

    defer wgpuDeviceRelease(device);

    root, root_ok := tgpu.initFromDevice(device);

    if !root_ok return false;

    defer tgpu.destroy(*root);

    // Creation under a validation scope: buffers and groups (the scene), then targets, then the
    // pipeline and its draw states, in the same order as cubes.ts. Catches WGSL, layout, depth-state
    // and multisample descriptor mistakes before the first draw.
    wgpuDevicePushErrorScope(device, .Validation);

    scene, scene_ok := create_cubes_scene(*root, SMOKE_FORMAT, true, 2024);

    frame: Smoke_Frame;
    frame_ok := false;
    pipeline_ok := false;

    if scene_ok {
        frame, frame_ok = make_frame(*root, 256, 256);

        if frame_ok {
            pipeline, pipeline_created := create_cubes_pipeline(*root, *scene.layout, SMOKE_FORMAT,
                                                               true, CUBES_SAMPLE_COUNT);
            pipeline_ok = pipeline_created;

            if pipeline_created pipeline_ok = use_cubes_pipeline(*scene, pipeline);
        }
    }

    error_type, message := webgpu_pop_error_scope(instance, device);

    check(*checks, *failures, scene_ok && error_type == .NoError,
          "scene creation failed: % %", error_type, message);
    check(*checks, *failures, frame_ok, "could not create the 256 x 256 targets");
    check(*checks, *failures, pipeline_ok && scene.pipeline.pipeline != null,
          "pipeline creation failed");

    if !scene_ok || !frame_ok || !pipeline_ok || scene.pipeline.pipeline == null || error_type != .NoError return false;

    check(*checks, *failures, scene.pipeline.has_depth, "the main pipeline has no depth state");
    check(*checks, *failures, scene.pipeline.sample_count == CUBES_SAMPLE_COUNT,
          "the main pipeline has % samples", scene.pipeline.sample_count);
    check(*checks, *failures, scene.pipeline.depth_format == CUBES_DEPTH_FORMAT,
          "the main pipeline has depth format %", scene.pipeline.depth_format);

    // The window order is one two-instance cube pass and one plane pass.
    check(*checks, *failures, cubes_pass_count(s32.[0, 1, 2]) == 2,
          "the window order is not two passes");
    check(*checks, *failures, cubes_pass_count(s32.[2, 1, 0]) == 3,
          "the reversed order is not three passes");
    check(*checks, *failures, cubes_pass_count(s32.[0, 2]) == 2 && cubes_pass_count(s32.[1]) == 1,
          "explicit orders do not map to one pass per emitted object");

    defer release_frame(*frame);

    if !write_cubes_camera(*root, *scene, 1.0) return false;

    stable_count: s64;
    #if tgpu.LEDGER_DEBUG {
        stable_count = tgpu.rootLiveCount(*root);
    }

    // --- Order independence, occlusion and resolve at 256 x 256 ---------------------------------
    if !smoke_scene_checks(instance, device, *root, *scene, *frame, 256, 256, *checks, *failures) return false;

    // An instance upload must change the frame, and restoring the rotations must reproduce it.
    if !smoke_rotation_check(instance, device, *root, *scene, *frame, 256, 256, *checks, *failures) return false;

    #if tgpu.LEDGER_DEBUG {
        check(*checks, *failures, tgpu.rootLiveCount(*root) == stable_count,
              "rendering changed the live record count from % to %", stable_count, tgpu.rootLiveCount(*root));
    }

    // --- Second size: recreate targets and the camera projection ---------------------------------
    release_frame(*frame);

    frame, frame_ok = make_frame(*root, 320, 200);

    check(*checks, *failures, frame_ok, "could not create the 320 x 200 targets");

    if !frame_ok return false;

    if !write_cubes_camera(*root, *scene, 320.0 / 200.0) return false;

    #if tgpu.LEDGER_DEBUG {
        check(*checks, *failures, tgpu.rootLiveCount(*root) == stable_count,
              "recreating targets changed the live record count from % to %",
              stable_count, tgpu.rootLiveCount(*root));
    }

    if !smoke_scene_checks(instance, device, *root, *scene, *frame, 320, 200, *checks, *failures) return false;

    if png_path.count {
        pixels := smoke_render(instance, device, *root, *scene, *frame, s32.[0, 1, 2], SMOKE_CLEAR);

        defer array_free(pixels);

        if pixels.count == 320 * 200 * 4 {
            image := Image.{ width = 320, height = 200, format = .RGBA8, pixels = pixels };
            png := encode_png(image);

            defer array_free(png);

            check(*checks, *failures, write_entire_file(png_path, png.data, png.count), "could not write %", png_path);
        }
    }

    // --- Colour-format rebuild reuses the scene and the typed shared-layout path ------------------
    smoke_cubes_pipeline_rebuild(*root, *scene, *checks, *failures);

    // --- Negative control: the same order without a depth test is not order independent ----------
    // The overlap region is plane-first below, so with depth disabled and the plane drawn last the
    // plane must win. If it does not, the depth checks above prove nothing.
    no_depth, no_depth_ok := create_cubes_pipeline(*root, *scene.layout, SMOKE_FORMAT, false,
                                                   CUBES_SAMPLE_COUNT);

    check(*checks, *failures, no_depth_ok, "could not create the depth-free pipeline");

    if no_depth_ok {
        if !use_cubes_pipeline(*scene, no_depth) return false;

        overlap, overlap_pixels, overlap_ok := smoke_overlap(instance, device, *root, *scene, *frame,
                                                             320, 200, *checks, *failures);
        defer array_free(overlap_pixels);

        if overlap_ok && overlap > 0 {
            pixels := smoke_render(instance, device, *root, *scene, *frame, s32.[0, 1, 2], SMOKE_CLEAR);
            defer array_free(pixels);

            if pixels.count == 320 * 200 * 4 {
                first := overlap_pixels[0];
                base := first * 4;
                plane_wins := pixel_near(pixels, base, BLUE, 2);

                check(*checks, *failures, plane_wins,
                      "depth-free plane-last order did not paint the overlap plane blue");
            } else {
                check(*checks, *failures, false, "the depth-free frame has % bytes", pixels.count);
            }
        }
    }

    print("cubes smoke: % checks, % failed\n", checks, failures);

    return failures == 0;
}

// The checks shared by both sizes: corner clear colour, overlap, order independence, blended
// silhouettes and CPU-projected cube centres.
smoke_scene_checks :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, scene: *Cubes_Scene,
                       frame: *Smoke_Frame, width, height: s32, checks: *s64, failures: *s64) -> bool {
    aspect := cast(float) width / cast(float) height;

    if !write_cubes_camera(root, scene, aspect) return false;

    pixels_a := smoke_render(instance, device, root, scene, frame, s32.[0, 1, 2], SMOKE_CLEAR);
    defer array_free(pixels_a);

    check(checks, failures, pixels_a.count == width * height * 4,
          "% x %: frame has % bytes", width, height, pixels_a.count);

    if pixels_a.count != width * height * 4 return false;

    // Corner is the clear colour.
    corner := pixel_at(pixels_a, cast(s64) width, 2, 2);
    check(checks, failures, pixel_matches(corner, CLEAR_RGB, 2),
          "% x %: corner is (%, %, %, %), expected the clear colour",
          width, height, corner[0], corner[1], corner[2], corner[3]);

    overlap, overlap_pixels, overlap_ok := smoke_overlap(instance, device, root, scene, frame,
                                                         width, height, checks, failures);
    defer array_free(overlap_pixels);

    if !overlap_ok return false;

    check(checks, failures, overlap > 0, "% x %: no pixels are covered by both the plane and cube 1",
          width, height);

    if overlap == 0 return false;

    pixels_b := smoke_render(instance, device, root, scene, frame, s32.[2, 1, 0], SMOKE_CLEAR);
    defer array_free(pixels_b);

    check(checks, failures, pixels_b.count == width * height * 4,
          "% x %: reversed frame has % bytes", width, height, pixels_b.count);

    if pixels_b.count != width * height * 4 return false;

    order_mismatches: s64;
    wrong_colour: s64;

    for pixel_index: overlap_pixels {
        base := pixel_index * 4;

        for component: 0..3 {
            if pixels_a[base + component] != pixels_b[base + component] {
                order_mismatches += 1;
                break;
            }
        }

        if !pixel_near(pixels_a, base, RED, 2) wrong_colour += 1;
    }

    check(checks, failures, order_mismatches == 0,
          "% x %: % of % overlap pixels differ between draw orders",
          width, height, order_mismatches, overlap);

    check(checks, failures, wrong_colour == 0,
          "% x %: % of % overlap pixels are not cube 1's colour",
          width, height, wrong_colour, overlap);

    // MSAA resolve: at least some silhouette pixels are blends of an object colour and the clear.
    blended: s64;

    for pixel_index: 0..cast(s64) width * cast(s64) height - 1 {
        base := pixel_index * 4;

        if pixel_near(pixels_a, base, RED, 1) continue;
        if pixel_near(pixels_a, base, GREEN, 1) continue;
        if pixel_near(pixels_a, base, BLUE, 1) continue;
        if pixel_near(pixels_a, base, CLEAR_RGB, 1) continue;

        blended += 1;
    }

    check(checks, failures, blended > 0, "% x %: no blended silhouette pixels", width, height);

    // The CPU projection of each cube's centre lands on that cube's flat colour.
    cube_one := projected_pixel(scene.*, xyz(-2, 0, 0), width, height);
    cube_two := projected_pixel(scene.*, xyz(2, 0, 0), width, height);

    check(checks, failures, pixel_near(pixels_a, (cube_one[1] * cast(s64) width + cube_one[0]) * 4, RED, 4),
          "% x %: cube 1's projected centre % hasn't its colour", width, height, cube_one);
    check(checks, failures, pixel_near(pixels_a, (cube_two[1] * cast(s64) width + cube_two[0]) * 4, GREEN, 4),
          "% x %: cube 2's projected centre % hasn't its colour", width, height, cube_two);

    // Each instance record is addressable on its own: cube 1 at record 0, cube 2 at record 1 and
    // the plane at record 2. These are one-instance draws with `first_instance` 0, 1 and 2.
    cube_one_only := smoke_render(instance, device, root, scene, frame, s32.[0], SMOKE_CLEAR);
    defer array_free(cube_one_only);

    cube_two_only := smoke_render(instance, device, root, scene, frame, s32.[1], SMOKE_CLEAR);
    defer array_free(cube_two_only);

    plane_only := smoke_render(instance, device, root, scene, frame, s32.[2], SMOKE_CLEAR);
    defer array_free(plane_only);

    if cube_one_only.count != width * height * 4 || cube_two_only.count != width * height * 4 ||
       plane_only.count != width * height * 4 {
        check(checks, failures, false, "% x %: the isolated frames have unexpected sizes", width, height);
        return false;
    }

    one_base := (cube_one[1] * cast(s64) width + cube_one[0]) * 4;
    two_base := (cube_two[1] * cast(s64) width + cube_two[0]) * 4;
    plane_centre := projected_pixel(scene.*, xyz(0, -2, 0), width, height);
    plane_base := (plane_centre[1] * cast(s64) width + plane_centre[0]) * 4;

    check(checks, failures, pixel_near(cube_one_only, one_base, RED, 4),
          "% x %: record 0 alone is not cube 1", width, height);
    check(checks, failures, pixel_near(cube_two_only, one_base, CLEAR_RGB, 2),
          "% x %: record 1 alone painted cube 1's centre", width, height);
    check(checks, failures, pixel_near(cube_two_only, two_base, GREEN, 4),
          "% x %: record 1 alone is not cube 2", width, height);
    check(checks, failures, pixel_near(cube_one_only, two_base, CLEAR_RGB, 2),
          "% x %: record 0 alone painted cube 2's centre", width, height);
    check(checks, failures, pixel_near(plane_only, plane_base, BLUE, 2),
          "% x %: record 2 alone is not the plane at %", width, height, plane_centre);

    return true;
}

// Rotating the cubes rewrites the instance records: the frame must change, and restoring the
// identity rotations must reproduce the original frame exactly.
smoke_rotation_check :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, scene: *Cubes_Scene,
                         frame: *Smoke_Frame, width, height: s32, checks: *s64, failures: *s64) -> bool {
    before := smoke_render(instance, device, root, scene, frame, s32.[0, 1, 2], SMOKE_CLEAR);
    defer array_free(before);

    check(checks, failures, before.count == width * height * 4,
          "% x %: the pre-rotation frame has % bytes", width, height, before.count);

    if before.count != width * height * 4 return false;

    if !rotate_cubes(root, scene, 40, 15) {
        check(checks, failures, false, "% x %: could not upload a cube rotation", width, height);
        return false;
    }

    after := smoke_render(instance, device, root, scene, frame, s32.[0, 1, 2], SMOKE_CLEAR);
    defer array_free(after);

    check(checks, failures, after.count == before.count,
          "% x %: the rotated frame has % bytes", width, height, after.count);

    if after.count != before.count return false;

    differing: s64;

    for index: 0..before.count - 1 {
        if before[index] != after[index] differing += 1;
    }

    check(checks, failures, differing > 0,
          "% x %: rotating the cube instances did not change the frame", width, height);

    for index: 0..CUBES_CUBE_COUNT - 1 scene.cube_rotations[index] = IDENTITY;

    if !write_cube_instances(root, scene) {
        check(checks, failures, false, "% x %: could not restore the cube instances", width, height);
        return false;
    }

    restored := smoke_render(instance, device, root, scene, frame, s32.[0, 1, 2], SMOKE_CLEAR);
    defer array_free(restored);

    check(checks, failures, restored.count == before.count,
          "% x %: the restored frame has % bytes", width, height, restored.count);

    if restored.count != before.count return false;

    restored_mismatches: s64;

    for index: 0..before.count - 1 {
        if before[index] != restored[index] restored_mismatches += 1;
    }

    check(checks, failures, restored_mismatches == 0,
          "% x %: restoring the identity rotations changed % pixels", width, height, restored_mismatches);

    return true;
}

// Recreates only the colour pipeline for another surface format, as the window's format-recovery
// path does. The offscreen target stays RGBA8Unorm, so this checks creation and rebinding rather
// than drawing with the rebuilt pipeline, then restores a live RGBA pipeline for the remaining smoke.
smoke_cubes_pipeline_rebuild :: (root: *tgpu.Root, scene: *Cubes_Scene, checks: *s64, failures: *s64) {
    mesh_record := scene.cube_mesh.record;
    plane_record := scene.plane_mesh.record;
    index_record := scene.index_buffer.record;
    instance_record := scene.instance_buffer.record;
    camera_record := scene.camera.buffer.record;
    layout_record := scene.layout.record;
    group_record := scene.camera_group.group_record;

    #if tgpu.LEDGER_DEBUG {
        before := tgpu.rootLiveCount(root);
    }

    tgpu.release(*scene.pipeline);
    scene.format = .BGRA8Unorm;
    rebuilt, created := create_cubes_pipeline(root, *scene.layout, scene.format, true, CUBES_SAMPLE_COUNT);
    scene.pipeline = rebuilt;

    check(checks, failures, created && rebuilt.pipeline != null && rebuilt.color_format == .BGRA8Unorm &&
                              rebuilt.has_depth && rebuilt.depth_format == CUBES_DEPTH_FORMAT &&
                              rebuilt.sample_count == CUBES_SAMPLE_COUNT,
          "the BGRA8Unorm pipeline rebuild did not preserve the colour, depth and sample state");

    if created {
        check(checks, failures, scene.cube_mesh.record == mesh_record &&
                               scene.plane_mesh.record == plane_record &&
                               scene.index_buffer.record == index_record &&
                               scene.instance_buffer.record == instance_record &&
                               scene.camera.buffer.record == camera_record &&
                               scene.layout.record == layout_record &&
                               scene.camera_group.group_record == group_record,
              "pipeline rebuild replaced a scene resource instead of reusing it");

        if use_cubes_pipeline(scene, rebuilt) {
            check(checks, failures, scene.cube_state.pipeline.pipeline == rebuilt.pipeline &&
                                   scene.plane_state.pipeline.pipeline == rebuilt.pipeline,
                  "pipeline rebuild did not rebind both prepared draw states");
        } else {
            check(checks, failures, false, "pipeline rebuild could not rebind the draw states");
        }

        tgpu.release(*scene.pipeline);
    }

    scene.format = SMOKE_FORMAT;
    restored, restored_ok := create_cubes_pipeline(root, *scene.layout, scene.format, true, CUBES_SAMPLE_COUNT);

    if restored_ok {
        scene.pipeline = restored;

        if use_cubes_pipeline(scene, restored) {
            check(checks, failures, restored.color_format == SMOKE_FORMAT &&
                                   scene.cube_state.pipeline.pipeline == restored.pipeline &&
                                   scene.plane_state.pipeline.pipeline == restored.pipeline,
                  "the RGBA8Unorm pipeline restore did not rebind both prepared draw states");
        } else {
            check(checks, failures, false, "the RGBA8Unorm pipeline restore could not rebind the draw states");
        }
    } else {
        check(checks, failures, false, "the RGBA8Unorm pipeline restore was not created");
    }

    #if tgpu.LEDGER_DEBUG {
        after := tgpu.rootLiveCount(root);
        check(checks, failures, after == before,
              "pipeline rebuild left % live records, expected % after replacing one pipeline", after, before);
    }
}

// Pixels covered by the plane alone and by cube 1 alone: both renders must show the object's pure
// colour, which means the pixel is fully inside both silhouettes.
smoke_overlap :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, scene: *Cubes_Scene,
                  frame: *Smoke_Frame, width, height: s32, checks: *s64, failures: *s64) -> count: s64, pixels: [..] s64, ok: bool {
    cube_pixels := smoke_render(instance, device, root, scene, frame, s32.[0], SMOKE_CLEAR);
    defer array_free(cube_pixels);

    plane_pixels := smoke_render(instance, device, root, scene, frame, s32.[2], SMOKE_CLEAR);
    defer array_free(plane_pixels);

    if cube_pixels.count != width * height * 4 || plane_pixels.count != width * height * 4 {
        check(checks, failures, false, "% x %: mask frames are % and % bytes",
              width, height, cube_pixels.count, plane_pixels.count);
        return count, pixels, false;
    }

    for pixel_index: 0..cast(s64) width * cast(s64) height - 1 {
        base := pixel_index * 4;

        if pixel_near(cube_pixels, base, RED, 2) && pixel_near(plane_pixels, base, BLUE, 2) {
            count += 1;
            array_add(*pixels, pixel_index);
        }
    }

    return count, pixels, true;
}

// Projects a world position with the scene camera and returns the nearest pixel.
projected_pixel :: (scene: Cubes_Scene, position: Vector3, width, height: s32) -> [2] s64 {
    camera := scene.camera_control;
    camera.aspect = cast(float) width / cast(float) height;
    clip := camera_projection(camera) * support.orbit_view(camera) * xyzw(position.x, position.y, position.z, 1);
    ndc_x := clip.x / clip.w;
    ndc_y := clip.y / clip.w;
    x := cast(s64) ((ndc_x * 0.5 + 0.5) * cast(float) width);
    y := cast(s64) ((0.5 - ndc_y * 0.5) * cast(float) height);

    if x < 0 x = 0;
    if x > width - 1 x = width - 1;
    if y < 0 y = 0;
    if y > height - 1 y = height - 1;

    return .[x, y];
}

check :: (checks: *s64, failures: *s64, ok: bool, message: string, args: ..Any) {
    checks.* += 1;

    if ok return;

    failures.* += 1;
    print("FAIL: %\n", tprint(message, ..args));
}
