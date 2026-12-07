// Windowed GPU confetti. Build with:
//   jaic -import_dir modules examples/confetti/main.jai -exe confetti
#import "Basic";
support :: #import "Example_Support";
#import "Input";
#import "Extensions/WebGPU";
#load "confetti.jai";

main :: () {
    args := get_command_line_arguments();
    frame_limit: s32;

    index := 1;

    while index < args.count {
        arg := args[index];

        if arg == "--frames" && index + 1 < args.count {
            frame_limit = cast(s32) string_to_int(args[index + 1]);
            index += 2;
        } else {
            print("usage: confetti [--frames N]\n");
            exit(2);
        }
    }

    if !run_window(frame_limit) exit(1);
}

run_window :: (frame_limit: s32) -> bool {
    app, opened := support.open_window("TypeGPU confetti");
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

    confetti, confetti_ok := create_confetti(*root, tgpu.contextFormat(*canvas), 0xC0FFEE);

    if !confetti_ok return false;

    print("confetti: % x %, surface format %, present mode %, alpha mode %\n",
          tgpu.contextWidth(*canvas), tgpu.contextHeight(*canvas), tgpu.contextFormat(*canvas),
          tgpu.contextPresentMode(*canvas), tgpu.contextAlphaMode(*canvas));

    frames := 0;
    elapsed_ms: s64;
    clock: support.Frame_Clock;

    while frame_limit == 0 || frames < frame_limit {
        support.poll_events();

        quit := false;
        reset := false;

        for events_this_frame {
            if it.type == .QUIT quit = true;

            if it.type == .KEYBOARD && it.key_pressed {
                if it.key_code == .ESCAPE quit = true;
                if it.key_code == .SPACEBAR reset = true;
            }
        }

        if quit break;

        // A click anywhere in the window drops a fresh batch, like the reference.
        if input_button_states[Key_Code.MOUSE_BUTTON_LEFT] & .START reset = true;

        width, height, size_status := tgpu.contextRefreshSize(*canvas, *root);

        if size_status == .SUSPENDED {
            sleep_milliseconds(16);
            continue;
        }

        if size_status == .FAILED return false;

        if size_status == .REBUILD_REQUIRED {
            log_error("confetti: the canvas format changed; rebuild the pipeline for %", tgpu.contextFormat(*canvas));
            return false;
        }

        _, delta_seconds := support.clock_tick(*clock, quantize_ms = true);
        delta_ms := min(100, cast(s64) (delta_seconds * 1000.0 + 0.5));
        elapsed_ms += delta_ms;

        if reset && !randomize_positions(*confetti, *root) return false;

        if !update_confetti(*confetti, *root, cast(float32) delta_ms, cast(float32) elapsed_ms) return false;

        outcome := draw_confetti(*confetti, *canvas, *root, width, height);

        // Drain callbacks such as uncaptured validation errors on every iteration.
        wgpuInstanceProcessEvents(app.instance);

        if outcome == .Failed return false;

        if outcome == .Skipped {
            sleep_milliseconds(1);
            continue;
        }

        frames += 1;
    }

    print("confetti: drew % frames\n", frames);

    return true;
}
