// Native bitpacked Game of Life. Build with:
//   jaic -import_dir modules examples/game-of-life/main.jai -exe game_of_life
//
// Left drag paints, the wheel zooms, right-click locks the view, Escape quits.
// One-finger touch draws at 1x and pans while zoomed; two-finger pinch is not exposed by the native pump.
#import "Basic";
#import "Input";
#import "Window_Creation";
#import "Extensions/WebGPU";
support :: #import "Example_Support";
#load "game_of_life.jai";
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
                print("usage: game-of-life [--frames N] [--trace]\n");
            } else {
                print("usage: game-of-life [--frames N]\n");
            }
            exit(2);
        }
    }

    if !run_window(frame_limit, trace) exit(1);
}

run_window :: (frame_limit: s32, trace := false) -> bool {
    app, opened := support.open_window("TypeGPU Game of Life");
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
        alpha_mode = .Opaque,
    });
    if !canvas_ok return false;

    clock: support.Frame_Clock;
    startup_ns, startup_time_ok := to_nanoseconds(current_time_monotonic());
    startup_seed: u32;
    if startup_time_ok startup_seed = cast(u32) ((startup_ns / 1_000_000) % GOL_MAX_SEED);
    scene, scene_ok := create_game_of_life_scene(*root, tgpu.contextFormat(*canvas), seed = startup_seed);
    if !scene_ok return false;

    input: gl_Input_State;
    gl_input_init(*input);
    drag: support.Pointer_Drag;
    pointer_events: [..] gl_Pointer_Event;
    defer array_free(pointer_events);
    frames: s32;
    elapsed_seconds: float;

    print("game-of-life: % x %, format %, present mode %, alpha mode %\n",
          tgpu.contextWidth(*canvas), tgpu.contextHeight(*canvas), scene.format,
          tgpu.contextPresentMode(*canvas), tgpu.contextAlphaMode(*canvas));

    #if tgpu.LEDGER_DEBUG {
        expected_live := tgpu.rootLiveCount(*root);
    }

    while frame_limit == 0 || frames < frame_limit {
        support.pointer_update_window_events(app.window, *drag, null, *pointer_events);

        quit := false;
        for events_this_frame {
            if it.type == .QUIT quit = true;
            if it.type == .KEYBOARD && it.key_pressed && it.key_code == .ESCAPE quit = true;
            if it.type == .MOUSE_WHEEL {
                // Jacket's positive wheel delta is wheel-up; the local helper accepts browser deltaY.
                gl_wheel(*input, -cast(float) it.wheel_delta);
            }
        }
        if quit break;

        width, height, size_status := tgpu.contextRefreshSize(*canvas, *root);
        if size_status == .SUSPENDED {
            gl_pointer_stop(*input);
            sleep_milliseconds(16);
            continue;
        }
        if size_status == .FAILED return false;

        _, _, client_width, client_height, client_ok := get_dimensions(app.window, false);
        for event: pointer_events {
            if event.kind != .DOWN && event.kind != .MOVE {
                gl_apply_pointer_event(*input, event, .{});
                continue;
            }
            if !client_ok continue;
            if event.kind == .MOVE &&
               (event.x < 0 || event.y < 0 || event.x >= cast(float) client_width || event.y >= cast(float) client_height) {
                gl_pointer_stop(*input);
                continue;
            }
            screen, screen_ok := gl_client_to_screen(event.x, event.y, client_width, client_height, width, height);
            if screen_ok gl_apply_pointer_event(*input, event, screen);
        }

        if size_status == .REBUILD_REQUIRED {
            if !gol_rebuild_display_pipeline(*root, *scene, tgpu.contextFormat(*canvas)) return false;
            tgpu.contextRebuildComplete(*canvas);
            #if tgpu.LEDGER_DEBUG {
                if tgpu.rootLiveCount(*root) != expected_live {
                    log_error("game-of-life: format recovery changed the root ledger");
                    return false;
                }
            }
            continue;
        }

        zoom := GOL_Zoom_Data.{ enabled = 0, level = cast(float32) input.zoom_level,
                                centerX = cast(float32) input.zoom_center.x,
                                centerY = cast(float32) input.zoom_center.y };
        if input.zoom_level > gl_MIN_ZOOM zoom.enabled = 1;
        if !tgpu.write(scene.uniforms.zoom, zoom) return false;

        has_stroke, start, end := gl_stroke_segment(*input);
        if has_stroke {
            stroke := GOL_Brush_Stroke.{
                start = float32.[start.x, start.y],
                end = float32.[end.x, end.y],
                radius = GOL_BRUSH_RADIUS,
                mode = GOL_BRUSH_MODE,
            };
            if !gol_paint(*scene, stroke) return false;
        }

        elapsed_seconds, _ = support.clock_tick(*clock);
        timestamp_ms := cast(u32) floor(elapsed_seconds * 1000.0);
        for step: 0..GOL_STEPS_PER_FRAME - 1 {
            if !gol_step(*scene, timestamp_ms) return false;
        }

        outcome := gol_draw(*scene, .{ context = *canvas }, width, height);
        wgpuInstanceProcessEvents(app.instance);
        if outcome == .Failed return false;
        if outcome == .Skipped {
            sleep_milliseconds(1);
            continue;
        }

        #if tgpu.LEDGER_DEBUG {
            if tgpu.rootLiveCount(*root) != expected_live {
                log_error("game-of-life: a frame changed the root ledger");
                return false;
            }
        }
        frames += 1;
    }

    print("game-of-life: drew % frames at % seconds\n", frames, elapsed_seconds);
    #if tgpu.LEDGER_DEBUG {
        if trace {
            tgpu.destroy(*root);
            kinds := tgpu.rootTrace(*root);
            print("game-of-life trace: % records\n", kinds.count);
            for kind: kinds print("  %\n", kind);
        }
    }
    return true;
}
