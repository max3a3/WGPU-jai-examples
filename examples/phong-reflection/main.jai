// Windowed phong reflection on the loaded teapot. Build with:
//   jaic -import_dir modules examples/phong-reflection/main.jai -exe phong
//
// The OBJ is read from `assets/phong/teapot.obj` beside the executable. Left drag orbits, Shift +
// left or middle drag translates the camera, the wheel zooms, Escape or closing the window quits.
#import "Basic";
support :: #import "Example_Support";
#import "Input";
#import "Window_Creation";
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";
#load "phong.jai";
#load "input.jai";

main :: () {
    args := get_command_line_arguments();
    frame_limit: s32;
    trace := false;

    index := 1;

    while index < args.count {
        arg := args[index];

        if arg == "--frames" && index + 1 < args.count {
            frame_limit = cast(s32) string_to_int(args[index + 1]);
            index += 2;
        } else if tgpu.LEDGER_DEBUG && arg == "--trace" {
            trace = true;
            index += 1;
        } else {
            #if tgpu.LEDGER_DEBUG {
                print("usage: phong [--frames N] [--trace]\n");
            } else {
                print("usage: phong [--frames N]\n");
            }
            exit(2);
        }
    }

    if !run_window(frame_limit, trace) exit(1);
}

run_window :: (frame_limit: s32, trace := false) -> bool {
    app, opened := support.open_window("TypeGPU phong reflection");
    if !opened return false;
    defer support.close_window(*app);

    root, root_ok := tgpu.initFromDevice(app.device);

    if !root_ok return false;

    #if tgpu.LEDGER_DEBUG {
        defer array_free(root.trace);
        if trace tgpu.rootEnableTrace(*root);
    }
    defer tgpu.destroy(*root);

    canvas, canvas_ok := tgpu.configureContext(*root, .{
        window = app.window,
        surface = app.surface,
        adapter = app.adapter,
        alpha_mode = .Premultiplied,
    });

    if !canvas_ok return false;

    format := tgpu.contextFormat(*canvas);
    scene, scene_ok := create_phong_scene(*root, format);

    if !scene_ok return false;

    depth: Phong_Depth;
    defer release_phong_depth(*depth);

    initial_width := tgpu.contextWidth(*canvas);
    initial_height := tgpu.contextHeight(*canvas);

    if initial_width > 0 && initial_height > 0 {
        if !recreate_phong_depth(*root, *depth, initial_width, initial_height) return false;
    }

    pipeline, pipeline_ok := create_phong_pipeline(*root, *scene);

    if !pipeline_ok return false;

    if !use_phong_pipeline(*scene, pipeline) return false;

    camera_dirty := true;
    native_drag: Phong_Drag = .{ allowed_buttons = support.POINTER_LEFT | support.POINTER_MIDDLE };
    camera_drag: Phong_Drag;
    pointer_events: [..] Phong_Pointer_Event;
    defer array_free(pointer_events);
    frames := 0;

    print("phong: % x %, surface format %, present mode %, alpha mode %\n",
          tgpu.contextWidth(*canvas), tgpu.contextHeight(*canvas), tgpu.contextFormat(*canvas),
          tgpu.contextPresentMode(*canvas), tgpu.contextAlphaMode(*canvas));

    while frame_limit == 0 || frames < frame_limit {
        if update_phong_window_events(app.window, *scene.camera_control, *native_drag, *camera_drag,
                                      *pointer_events) camera_dirty = true;

        quit := false;

        for events_this_frame {
            if it.type == .QUIT quit = true;
            if it.type == .KEYBOARD && it.key_pressed && it.key_code == .ESCAPE quit = true;

            if it.type == .MOUSE_WHEEL {
                phong_camera_zoom(*scene.camera_control, it.wheel_delta);
                camera_dirty = true;
            }
        }

        if quit break;

        width, height, size_status := tgpu.contextRefreshSize(*canvas, *root);

        if size_status == .SUSPENDED {
            sleep_milliseconds(16);
            continue;
        }

        if size_status == .FAILED return false;

        if size_status == .REBUILD_REQUIRED {
            // The surface format changed, so the pipeline no longer matches it. The depth format is
            // unaffected.
            tgpu.release(*scene.pipeline);
            scene.format = tgpu.contextFormat(*canvas);
            scene.pipeline, scene_ok = create_phong_pipeline(*root, *scene);

            if !scene_ok return false;

            if !use_phong_pipeline(*scene, scene.pipeline) return false;

            tgpu.contextRebuildComplete(*canvas);
            camera_dirty = true;
            continue;
        }

        if !depth.texture.root || depth.width != width || depth.height != height {
            if !recreate_phong_depth(*root, *depth, width, height) return false;
            camera_dirty = true;
        }

        if camera_dirty {
            if !write_phong_camera(*root, *scene, cast(float) width / cast(float) height) return false;
            camera_dirty = false;
        }

        outcome := draw_phong(*scene, *depth, canvas = *canvas);

        // Drain callbacks such as uncaptured validation errors on every iteration.
        wgpuInstanceProcessEvents(app.instance);

        if outcome == .Failed return false;

        if outcome == .Skipped {
            sleep_milliseconds(1);
            continue;
        }

        frames += 1;
    }

    print("phong: drew % frames\n", frames);

    #if tgpu.LEDGER_DEBUG {
        if trace {
            tgpu.destroy(*root);

            kinds := tgpu.rootTrace(*root);

            print("phong trace: % records\n", kinds.count);

            for kind: kinds print("  %\n", kind);
        }
    }

    return true;
}
