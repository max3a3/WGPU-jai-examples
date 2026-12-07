// Windowed cubes. Build with:
//   jaic -import_dir modules examples/cubes/main.jai -exe cubes
//
// Left drag orbits, Shift + left or middle drag translates the camera, right drag rotates the cubes,
// and the wheel zooms.
#import "Basic";
support :: #import "Example_Support";
#import "Input";
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";
#load "cubes.jai";

CUBES_CLEAR :: WGPUColor.{ 0.02, 0.02, 0.03, 1.0 };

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
                print("usage: cubes [--frames N] [--trace]\n");
            } else {
                print("usage: cubes [--frames N]\n");
            }
            exit(2);
        }
    }

    if !run_window(frame_limit, trace) exit(1);
}

run_window :: (frame_limit: s32, trace := false) -> bool {
    app, opened := support.open_window("TypeGPU cubes");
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
    scene, scene_ok := create_cubes_scene(*root, format);

    if !scene_ok return false;

    // Reference order: buffers and groups (the scene), then targets, then pipeline and draw states.
    targets: Cubes_Targets;
    defer release_cubes_targets(*targets);

    initial_width := tgpu.contextWidth(*canvas);
    initial_height := tgpu.contextHeight(*canvas);

    if initial_width > 0 && initial_height > 0 {
        if !recreate_cubes_targets(*root, *targets, initial_width, initial_height, scene.format) return false;
    }

    pipeline, pipeline_ok := create_cubes_pipeline(*root, *scene.layout, format, true, CUBES_SAMPLE_COUNT);

    if !pipeline_ok return false;

    if !use_cubes_pipeline(*scene, pipeline) return false;

    camera_dirty := true;
    drag := support.Pointer_Drag.{ allowed_buttons = support.POINTER_LEFT | support.POINTER_RIGHT | support.POINTER_MIDDLE };
    pointer_events: [..] support.Pointer_Event;
    defer array_free(pointer_events);
    pointer_active := false;
    pointer_x, pointer_y: float;
    frames := 0;

    print("cubes: % x %, surface format %, present mode %, alpha mode %\n",
          tgpu.contextWidth(*canvas), tgpu.contextHeight(*canvas), tgpu.contextFormat(*canvas),
          tgpu.contextPresentMode(*canvas), tgpu.contextAlphaMode(*canvas));

    while frame_limit == 0 || frames < frame_limit {
        support.pointer_update_window_events(app.window, *drag, events = *pointer_events,
                                             ordered_wheel = true);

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
            // The surface format changed: the old pipeline and its multisampled target no longer
            // match it.
            release_cubes_targets(*targets);
            tgpu.release(*scene.pipeline);
            scene.format = tgpu.contextFormat(*canvas);
            scene.pipeline, scene_ok = create_cubes_pipeline(*root, *scene.layout, scene.format,
                                                             true, CUBES_SAMPLE_COUNT);

            if !scene_ok return false;

            if !use_cubes_pipeline(*scene, scene.pipeline) return false;

            tgpu.contextRebuildComplete(*canvas);
            camera_dirty = true;
            continue;
        }

        if !targets.msaa.root || targets.width != width || targets.height != height {
            if !recreate_cubes_targets(*root, *targets, width, height, scene.format) return false;
            camera_dirty = true;
        }

        for event: pointer_events {
            if event.kind == .WHEEL {
                support.orbit_zoom(*scene.camera_control, event.wheel_delta * 0.05);
                camera_dirty = true;
            } else if event.kind == .DOWN {
                pointer_active = true;
                pointer_x = event.x;
                pointer_y = event.y;
            } else if event.kind == .MOVE {
                if pointer_active {
                    dx := event.x - pointer_x;
                    dy := event.y - pointer_y;
                    pointer_x = event.x;
                    pointer_y = event.y;

                    if (event.buttons & support.POINTER_MIDDLE) != 0 ||
                       ((event.buttons & support.POINTER_LEFT) != 0 && event.shift) {
                        support.camera_translate(*scene.camera_control, dx, dy);
                        camera_dirty = true;
                    } else if (event.buttons & support.POINTER_LEFT) != 0 {
                        support.orbit_drag(*scene.camera_control, dx, dy);
                        camera_dirty = true;
                    }

                    if (event.buttons & support.POINTER_RIGHT) != 0 {
                        if !rotate_cubes(*root, *scene, dx, dy) return false;
                    }
                }
            } else if event.kind == .UP {
                pointer_active = event.buttons != 0;
                pointer_x = event.x;
                pointer_y = event.y;
            } else if event.kind == .CANCEL || event.kind == .LOST_CAPTURE {
                pointer_active = false;
            }
        }

        if camera_dirty {
            if !write_cubes_camera(*root, *scene, cast(float) width / cast(float) height) return false;
            camera_dirty = false;
        }

        outcome := draw_cubes(*scene, *targets, s32.[0, 1, 2], CUBES_CLEAR, resolve_context = *canvas);

        // Drain callbacks such as uncaptured validation errors on every iteration.
        wgpuInstanceProcessEvents(app.instance);

        if outcome == .Failed return false;

        if outcome == .Skipped {
            sleep_milliseconds(1);
            continue;
        }

        frames += 1;
    }

    print("cubes: drew % frames\n", frames);

    #if tgpu.LEDGER_DEBUG {
        if trace {
            tgpu.destroy(*root);

            kinds := tgpu.rootTrace(*root);

            print("cubes trace: % records\n", kinds.count);

            for kind: kinds print("  %\n", kind);
        }
    }

    return true;
}
