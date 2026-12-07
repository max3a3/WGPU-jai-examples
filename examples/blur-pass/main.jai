// Windowed separable image blur. Build with:
//   jaic -import_dir modules examples/blur-pass/main.jai -exe blur_pass
#import "Basic";
support :: #import "Example_Support";
#import "Input";
#import "Extensions/WebGPU";
#load "blur.jai";

main :: () {
    args := get_command_line_arguments();
    frame_limit: s32;

    index := 1;

    while index < args.count {
        arg := args[index];

        if arg == "--frames" && index + 1 < args.count {
            frame_limit = cast(s32) string_to_int(args[index + 1]);
            if frame_limit < 0 {
                print("usage: blur_pass [--frames N]\n");
                exit(2);
            }
            index += 2;
        } else {
            print("usage: blur_pass [--frames N]\n");
            exit(2);
        }
    }

    if !run_window(frame_limit) exit(1);
}

run_window :: (frame_limit: s32) -> bool {
    app, opened := support.open_window("TypeGPU separable blur");
    if !opened return false;
    defer support.close_window(*app);

    root, root_ok := tgpu.initFromDevice(app.device);

    if !root_ok return false;
    defer tgpu.destroy(*root);

    canvas, canvas_ok := tgpu.configureContext(*root, .{
        window = app.window,
        surface = app.surface,
        adapter = app.adapter,
    });

    if !canvas_ok return false;

    image, image_ok := load_blur_image(BLUR_ASSET_PATH);

    if !image_ok return false;
    defer deinit(*image);

    scene, scene_ok := create_blur_scene(*root, tgpu.contextFormat(*canvas), image.width, image.height,
                                         BLUR_FILTER_DIM, BLUR_ITERATIONS);

    if !scene_ok return false;
    if !upload_blur_image(*scene, image) return false;
    if !run_blur(*scene) return false;

    print("blur pass: image % x %, filter %, iterations %, surface format %, alpha mode %\n",
          image.width, image.height, BLUR_FILTER_DIM, BLUR_ITERATIONS,
          tgpu.contextFormat(*canvas), tgpu.contextAlphaMode(*canvas));

    frames := 0;
    aspect_width, aspect_height: s32;

    while frame_limit == 0 || frames < frame_limit {
        support.poll_events();

        quit := false;

        for events_this_frame {
            if it.type == .QUIT quit = true;
            if it.type == .KEYBOARD && it.key_pressed && it.key_code == .ESCAPE quit = true;
        }

        if quit break;

        width, height, size_status := tgpu.contextRefreshSize(*canvas, *root);

        if size_status == .SUSPENDED {
            sleep_milliseconds(16);
            continue;
        }

        if size_status == .FAILED return false;

        if size_status == .REBUILD_REQUIRED {
            // Only the presentation pipeline depends on the surface format. The image, blur targets,
            // settings, groups and compute pipeline remain valid.
            tgpu.release(*scene.render_pipeline);
            scene.format = tgpu.contextFormat(*canvas);
            if !create_blur_render_pipeline(*root, *scene) return false;

            tgpu.contextRebuildComplete(*canvas);
            aspect_width = 0;
            aspect_height = 0;
            continue;
        }

        if aspect_width != width || aspect_height != height {
            if !write_blur_aspect(*scene, width, height) return false;
            aspect_width = width;
            aspect_height = height;
        }

        // The blur is cached: canvas extent does not change the source image, filter or pass count.
        outcome := draw_blur(*scene, canvas = *canvas);

        wgpuInstanceProcessEvents(app.instance);

        if outcome == .Failed return false;

        if outcome == .Skipped {
            sleep_milliseconds(1);
            continue;
        }

        frames += 1;
    }

    print("blur pass: drew % frames\n", frames);
    return true;
}
