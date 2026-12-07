// Windowed point light with omnidirectional shadows. Build with:
//   jaic -import_dir modules examples/point-light/main.jai -exe point_light
//
// Left drag orbits, the wheel zooms, Escape or closing the window quits.
#import "Basic";
support :: #import "Example_Support";
#import "Input";
#import "Window_Creation";
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";
#load "point_light.jai";
#load "pipelines.jai";
#load "frame.jai";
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
                print("usage: point-light [--frames N] [--trace]\n");
            } else {
                print("usage: point-light [--frames N]\n");
            }
            exit(2);
        }
    }

    if !run_window(frame_limit, trace) exit(1);
}

run_window :: (frame_limit: s32, trace := false) -> bool {
    app, opened := support.open_window("TypeGPU point light");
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
    });

    if !canvas_ok return false;

    format := tgpu.contextFormat(*canvas);
    scene, scene_ok := create_point_light_scene(*root, format, POINT_LIGHT_WINDOW_SHADOW_SIZE,
                                                POINT_LIGHT_SHADOW_FAR, POINT_LIGHT_PCF_SAMPLES);

    if !scene_ok return false;

    targets: Point_Light_Targets;
    defer release_point_light_targets(*targets);

    initial_width := tgpu.contextWidth(*canvas);
    initial_height := tgpu.contextHeight(*canvas);

    if initial_width > 0 && initial_height > 0 {
        if !recreate_point_light_targets(*root, *targets, initial_width, initial_height, scene.format) {
            return false;
        }
    }

    if !create_point_light_pipelines(*root, *scene) return false;

    camera_dirty := true;
    native_drag: Point_Light_Drag = .{ allowed_buttons = support.POINTER_LEFT | support.POINTER_MIDDLE };
    camera_drag: Point_Light_Drag;
    pointer_events: [..] Point_Light_Pointer_Event;
    defer array_free(pointer_events);
    clock: support.Frame_Clock;
    elapsed_seconds: float;
    frames := 0;

    print("point-light: % x %, shadow cube %, surface format %, present mode %, alpha mode %\n",
          tgpu.contextWidth(*canvas), tgpu.contextHeight(*canvas), scene.shadow_size,
          tgpu.contextFormat(*canvas), tgpu.contextPresentMode(*canvas),
          tgpu.contextAlphaMode(*canvas));

    while frame_limit == 0 || frames < frame_limit {
        if update_point_light_window_events(app.window, *scene.camera_control, *native_drag, *camera_drag,
                                            *pointer_events) camera_dirty = true;

        quit := false;

        for events_this_frame {
            if it.type == .QUIT quit = true;
            if it.type == .KEYBOARD && it.key_pressed && it.key_code == .ESCAPE quit = true;

            if it.type == .MOUSE_WHEEL {
                point_light_camera_zoom(*scene.camera_control, it.wheel_delta);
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
            // The surface format changed: the MSAA colour target and the two colour pipelines
            // must match it. The shadow pipeline, cube, views, sampler and geometry are format
            // independent.
            release_point_light_targets(*targets);
            tgpu.release(*scene.scene_pipeline);
            tgpu.release(*scene.marker_pipeline);
            scene.format = tgpu.contextFormat(*canvas);
            scene_pipeline, marker_pipeline, color_ok := create_point_light_color_pipelines(*root, *scene);

            if !color_ok return false;

            scene.scene_pipeline = scene_pipeline;
            scene.marker_pipeline = marker_pipeline;

            if !use_point_light_pipelines(*scene) return false;

            tgpu.contextRebuildComplete(*canvas);
            camera_dirty = true;
            continue;
        }

        if !targets.msaa.root || targets.width != width || targets.height != height {
            if !recreate_point_light_targets(*root, *targets, width, height, scene.format) return false;
            camera_dirty = true;
        }

        elapsed_seconds = support.clock_tick(*clock);

        aspect := cast(float) width / cast(float) height;

        if !point_light_update_frame(*root, *scene, elapsed_seconds, aspect, camera_dirty) return false;
        camera_dirty = false;

        outcome := draw_point_light(*scene, *targets, resolve_context = *canvas);

        // Drain callbacks such as uncaptured validation errors on every iteration.
        wgpuInstanceProcessEvents(app.instance);

        if outcome == .Failed return false;

        if outcome == .Skipped {
            sleep_milliseconds(1);
            continue;
        }

        frames += 1;
    }

    print("point-light: drew % frames at % seconds\n", frames, elapsed_seconds);

    #if tgpu.LEDGER_DEBUG {
        if trace {
            tgpu.destroy(*root);

            kinds := tgpu.rootTrace(*root);

            print("point-light trace: % records\n", kinds.count);

            for kind: kinds print("  %\n", kind);
        }
    }

    return true;
}
