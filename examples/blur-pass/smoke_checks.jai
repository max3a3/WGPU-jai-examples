// Numeric blur oracle, upload validation, real-image presentation and format-rebuild checks.

#import "Basic";
#import "Math";
#import "Extensions/WebGPU";

smoke_blur_fixture_case :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                            width, height: s32, filter_dim: u32, iterations: u32,
                            kind: Blur_Fixture_Kind, checks: *s64, failures: *s64) -> bool {
    label := "blur fixture";
    if kind == .CONSTANT label = "constant blur fixture";
    else if filter_dim == 1 label = "identity blur fixture";
    else if iterations > 1 label = "two-iteration blur fixture";

    wgpuDevicePushErrorScope(device, .Validation);

    scene, created := create_blur_scene(root, BLUR_SMOKE_FORMAT, width, height,
                                        filter_dim, iterations, true);
    uploaded := false;
    dispatched := false;

    fixture := blur_make_fixture(width, height, kind);

    if created {
        uploaded = tgpu.writeTexture(root, scene.source, fixture);
        if uploaded dispatched = run_blur(*scene);
    }

    error_type, message := webgpu_pop_error_scope(instance, device);

    check(checks, failures, created && error_type == .NoError,
          "%: scene creation failed: % %", label, error_type, message);
    check(checks, failures, uploaded, "%: source upload failed", label);
    check(checks, failures, dispatched, "%: compute dispatch failed", label);

    if !created || !uploaded || !dispatched || error_type != .NoError {
        array_free(fixture);
        return false;
    }

    actual_a := smoke_blur_read(instance, device, root, scene.texture_a, width, height);
    defer array_free(actual_a);
    actual_b := smoke_blur_read(instance, device, root, scene.texture_b, width, height);
    defer array_free(actual_b);

    pass_count := iterations * 2;
    expected_a, expected_b: [] u8;
    input := fixture;

    for pass: 0..pass_count - 1 {
        output := blur_cpu_pass(input, width, height, filter_dim, pass % 2 == 1);

        if pass > 0 && pass - 1 != pass_count - 2 array_free(input);

        if pass == pass_count - 2 expected_a = output;
        else if pass == pass_count - 1 expected_b = output;
        input = output;
    }

    array_free(fixture);
    defer array_free(expected_a);
    defer array_free(expected_b);

    mismatches_a, max_a := blur_compare(actual_a, expected_a, 1);
    mismatches_b, max_b := blur_compare(actual_b, expected_b, 1);
    first_a, actual_a_value, expected_a_value := blur_first_difference(actual_a, expected_a, 1);
    first_b, actual_b_value, expected_b_value := blur_first_difference(actual_b, expected_b, 1);

    check(checks, failures, actual_a.count == width * height * 4 && mismatches_a == 0,
          "%: A differs from the CPU horizontal/previous pass at % channels (max error %, first byte % is % vs %)",
          label, mismatches_a, max_a, first_a, actual_a_value, expected_a_value);
    check(checks, failures, actual_b.count == width * height * 4 && mismatches_b == 0,
          "%: B differs from the CPU final pass at % channels (max error %, first byte % is % vs %)",
          label, mismatches_b, max_b, first_b, actual_b_value, expected_b_value);

    return mismatches_a == 0 && mismatches_b == 0;
}

smoke_blur_upload_checks :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                             checks: *s64, failures: *s64) -> bool {
    texture, created := tgpu.createTexture(root, .{
        width = 1,
        height = 5,
        format = .RGBA8Unorm,
        usage = .CopyDst | .CopySrc,
        label = "blur narrow upload",
    });

    check(checks, failures, created, "could not create the narrow upload texture");
    if !created return false;
    defer tgpu.release(*texture);

    pixels: [5][4] u8 = .[
        .[  1,   2,   3,   4],
        .[ 10,  20,  30,  40],
        .[ 50,  60,  70,  80],
        .[ 90, 100, 110, 120],
        .[130, 140, 150, 160],
    ];

    packed: [] u8;
    packed.data = cast(*u8) pixels.data;
    packed.count = 20;

    count_before: s64;
    #if tgpu.LEDGER_DEBUG {
        count_before = tgpu.rootLiveCount(root);
    }

    uploaded := tgpu.writeTexture(root, texture, packed);
    check(checks, failures, uploaded, "the 4-byte row upload was rejected");
    check(checks, failures, tgpu.write(texture, packed), "the handle-based texture upload was rejected");

    actual := smoke_blur_read(instance, device, root, texture, 1, 5);
    defer array_free(actual);
    mismatches, max_error := blur_compare(actual, packed, 0);
    check(checks, failures, actual.count == 20 && mismatches == 0,
          "the narrow upload differs at % channels (max error %)", mismatches, max_error);

    short := packed;
    short.count -= 1;
    check(checks, failures, !tgpu.writeTexture(root, texture, short), "a short upload was accepted");

    long_pixels: [..] u8;
    array_resize(*long_pixels, 21);
    memcpy(long_pixels.data, pixels.data, 20);
    defer array_free(long_pixels);
    check(checks, failures, !tgpu.writeTexture(root, texture, long_pixels), "a long upload was accepted");

    one_pixel := pixels[0];

    wrong_usage, usage_ok := tgpu.createTexture(root, .{
        width = 1, height = 1, format = .RGBA8Unorm, usage = .TextureBinding,
    });
    check(checks, failures, usage_ok && !tgpu.writeTexture(root, wrong_usage, one_pixel),
          "an upload without CopyDst was accepted");
    if usage_ok tgpu.release(*wrong_usage);

    wrong_format, format_ok := tgpu.createTexture(root, .{
        width = 1, height = 1, format = .BGRA8Unorm, usage = .CopyDst,
    });
    check(checks, failures, format_ok && !tgpu.writeTexture(root, wrong_format, one_pixel),
          "a non-RGBA8 upload was accepted");
    if format_ok tgpu.release(*wrong_format);

    multisampled, sample_ok := tgpu.createTexture(root, .{
        width = 1, height = 1, format = .RGBA8Unorm, usage = .CopyDst | .RenderAttachment, sample_count = 4,
    });
    check(checks, failures, sample_ok && !tgpu.writeTexture(root, multisampled, one_pixel),
          "a multisampled upload was accepted");
    if sample_ok tgpu.release(*multisampled);

    layered, layer_ok := tgpu.createTexture(root, .{
        width = 1, height = 1, format = .RGBA8Unorm, usage = .CopyDst, layers = 2,
    });
    check(checks, failures, layer_ok && !tgpu.writeTexture(root, layered, one_pixel),
          "a layered upload was accepted");
    if layer_ok tgpu.release(*layered);

    released := texture;
    tgpu.release(*released);
    check(checks, failures, !tgpu.writeTexture(root, released, packed), "a released texture upload was accepted");
    check(checks, failures, !tgpu.write(released, packed), "a released handle-based texture upload was accepted");

    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root) == count_before - 2,
              "upload checks changed the live ledger count unexpectedly");
    }

    return true;
}

smoke_blur_real_image :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                          png_path: string, checks: *s64, failures: *s64) -> bool {
    image, loaded := load_blur_image(BLUR_ASSET_PATH);
    check(checks, failures, loaded, "could not load the real blur image");
    if !loaded return false;
    defer deinit(*image);

    check(checks, failures, image.width == 1024 && image.height == 1024,
          "the real image is % x %, expected 1024 x 1024", image.width, image.height);

    wgpuDevicePushErrorScope(device, .Validation);
    scene, created := create_blur_scene(root, BLUR_SMOKE_FORMAT, image.width, image.height,
                                        BLUR_FILTER_DIM, BLUR_ITERATIONS, true);
    uploaded := created && upload_blur_image(*scene, image);
    dispatched := uploaded && run_blur(*scene);
    error_type, message := webgpu_pop_error_scope(instance, device);

    check(checks, failures, created && error_type == .NoError,
          "real-image scene creation failed: % %", error_type, message);
    check(checks, failures, uploaded && dispatched, "real-image upload or blur failed");
    if !created || !uploaded || !dispatched || error_type != .NoError return false;

    #if tgpu.LEDGER_DEBUG {
        stable_count := tgpu.rootLiveCount(root);
    }

    blurred := smoke_blur_read(instance, device, root, scene.texture_b, image.width, image.height);
    defer array_free(blurred);
    check(checks, failures, blurred.count == 1024 * 1024 * 4, "the blurred JPEG has % bytes", blurred.count);
    if blurred.count != 1024 * 1024 * 4 return false;

    square := smoke_blur_present(instance, device, root, *scene, 1024, 1024);
    defer array_free(square);
    square_mismatches, square_max := blur_compare(square, blurred, 0);
    check(checks, failures, square.count == blurred.count && square_mismatches == 0,
          "square presentation differs from B at % channels (max error %)", square_mismatches, square_max);
    smoke_blur_write_png(png_path, square, 1024, 1024, checks, failures);

    wide := smoke_blur_present(instance, device, root, *scene, 320, 200);
    defer array_free(wide);
    smoke_blur_check_letterbox(wide, 320, 200, 1024, 1024, checks, failures, "wide");

    tall := smoke_blur_present(instance, device, root, *scene, 200, 320);
    defer array_free(tall);
    smoke_blur_check_letterbox(tall, 200, 320, 1024, 1024, checks, failures, "tall");

    repeated := smoke_blur_present(instance, device, root, *scene, 320, 200);
    defer array_free(repeated);
    repeat_mismatches, repeat_max := blur_compare(repeated, wide, 0);
    check(checks, failures, repeat_mismatches == 0,
          "repeated presentation differs at % channels (max error %)", repeat_mismatches, repeat_max);

    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root) == stable_count,
              "presentation changed the live record count from % to %", stable_count, tgpu.rootLiveCount(root));
    }

    smoke_blur_pipeline_rebuild(root, *scene, checks, failures);
    return true;
}

#scope_file

smoke_blur_check_letterbox :: (pixels: [] u8, width, height, image_width, image_height: s32,
                               checks: *s64, failures: *s64, label: string) {
    if pixels.count != width * height * 4 {
        check(checks, failures, false, "%: frame has % bytes", label, pixels.count);
        return;
    }

    canvas_aspect := cast(float) width / cast(float) height;
    image_aspect := cast(float) image_width / cast(float) image_height;
    display_width := width;
    display_height := height;

    if canvas_aspect > image_aspect {
        display_height = height;
        display_width = cast(s32) (cast(float) height * image_aspect + 0.5);
    } else {
        display_width = width;
        display_height = cast(s32) (cast(float) width / image_aspect + 0.5);
    }

    left := (width - display_width) / 2;
    top := (height - display_height) / 2;
    wrong_bars: s64;
    covered: s64;

    for y: 0..height - 1 {
        for x: 0..width - 1 {
            base := (cast(s64) y * width + x) * 4;
            inside := x >= left && x < left + display_width && y >= top && y < top + display_height;

            if inside {
                if !pixel_near(pixels, base, BLUR_BAR_RGB, 1) covered += 1;
            } else if !pixel_near(pixels, base, BLUR_BAR_RGB, 1) {
                wrong_bars += 1;
            }
        }
    }

    check(checks, failures, wrong_bars == 0, "%: % pixels outside the image are not the bar colour", label, wrong_bars);
    check(checks, failures, covered > display_width * display_height / 2,
          "%: only % image pixels differ from the bar colour", label, covered);
}

smoke_blur_pipeline_rebuild :: (root: *tgpu.Root, scene: *Blur_Scene,
                                checks: *s64, failures: *s64) {
    source_record := scene.source.record;
    a_record := scene.texture_a.record;
    b_record := scene.texture_b.record;
    sampler_record := scene.sampler.record;
    settings_record := scene.settings.buffer.record;
    compute_record := scene.compute_pipeline.record;

    #if tgpu.LEDGER_DEBUG {
        before := tgpu.rootLiveCount(root);
    }

    tgpu.release(*scene.render_pipeline);
    scene.format = .BGRA8Unorm;
    created := create_blur_render_pipeline(root, scene);
    rebuilt := scene.render_pipeline;

    check(checks, failures, created && rebuilt.pipeline != null && rebuilt.color_format == .BGRA8Unorm,
          "the BGRA8Unorm presentation pipeline was not rebuilt");

    if created {
        check(checks, failures, scene.source.record == source_record &&
                               scene.texture_a.record == a_record &&
                               scene.texture_b.record == b_record &&
                               scene.sampler.record == sampler_record &&
                               scene.settings.buffer.record == settings_record &&
                               scene.compute_pipeline.record == compute_record,
              "presentation rebuild replaced a blur resource");

        tgpu.release(*scene.render_pipeline);
    }

    scene.format = BLUR_SMOKE_FORMAT;
    restored_ok := create_blur_render_pipeline(root, scene);
    restored := scene.render_pipeline;
    check(checks, failures, restored_ok && restored.pipeline != null &&
                              restored.color_format == BLUR_SMOKE_FORMAT,
          "the RGBA8Unorm presentation pipeline was not restored");

    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root) == before,
              "presentation rebuild changed the live record count from % to %",
              before, tgpu.rootLiveCount(root));
    }
}
