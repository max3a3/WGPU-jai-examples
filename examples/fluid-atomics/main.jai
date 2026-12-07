// Native fluid-with-atomics client: window/device ownership, fixed-step scheduling and the frame
// loop. The sample scene runs automatically with the reference's default configuration.

#import "Basic";
#import "Input";
#import "Window_Creation";
#import "Extensions/WebGPU";
#load "fluid_atomics.jai";

USAGE :: "usage: fluid_atomics [--frames N]\n";

main :: () {
    args := get_command_line_arguments();
    defer free(args.data);

    frame_limit: s32;
    index := 1;

    while index < args.count {
        arg := args[index];

        if arg == "--frames" && index + 1 < args.count {
            count, valid, remainder := string_to_int(args[index + 1]);
            if !valid || remainder.count != 0 || count < 0 || count > 0x7fff_ffff {
                print(USAGE);
                exit(2);
            }
            frame_limit = cast(s32) count;
            index += 2;
        } else {
            print(USAGE);
            exit(2);
        }
    }

    if !run_window(frame_limit) exit(1);
}

run_window :: (frame_limit: s32) -> bool {
    app, opened := support.open_window("Fluid With Atomics");
    if !opened return false;
    defer support.close_window(*app);

    fluid: Fluid;
    defer deinit(*fluid);
    if !init_root(*fluid, app.instance, app.device) return false;
    if !attach_canvas(*fluid, app.window, app.surface, app.adapter) return false;

    width, height, _ := tgpu.contextRefreshSize(*fluid.canvas, *fluid.root);
    if !init_resources(*fluid, .{}, tgpu.contextFormat(*fluid.canvas)) return false;
    if !fluid_seed_sample(*fluid) return false;

    print("fluid-atomics: % x %, format %, present mode %, alpha mode %\n",
          fluid.config.width, fluid.config.height, fluid.format,
          tgpu.contextPresentMode(*fluid.canvas), tgpu.contextAlphaMode(*fluid.canvas));

    clock: support.Frame_Clock;
    scheduler: Fluid_Scheduler;
    redraw := true;
    frames: s32;
    idle_iterations: u64;
    last_width, last_height := width, height;

    while frame_limit == 0 || frames < frame_limit {
        support.poll_events();

        quit := false;
        for events_this_frame {
            if it.type == .QUIT quit = true;
            if it.type == .KEYBOARD && it.key_pressed && it.key_code == .ESCAPE quit = true;
        }
        if quit break;

        width, height, size_status := tgpu.contextRefreshSize(*fluid.canvas, *fluid.root);

        if size_status == .SUSPENDED {
            support.clock_sample(*clock, 0, false);
            wgpuInstanceProcessEvents(app.instance);
            sleep_milliseconds(16);
            continue;
        }

        if size_status == .FAILED return false;

        if size_status == .REBUILD_REQUIRED {
            if !fluid_rebuild_format(*fluid, tgpu.contextFormat(*fluid.canvas)) return false;
            redraw = true;
            continue;
        }

        if width != last_width || height != last_height {
            last_width = width;
            last_height = height;
            redraw = true;
        }

        _, delta_seconds := support.clock_tick(*clock);
        fluid_scheduler_advance(*scheduler, delta_seconds * 1000.0);

        simulate := scheduler.pending;

        if !simulate && !redraw {
            // Wait toward the next deadline without spinning; input polling resumes after the bound.
            idle_iterations += 1;
            remaining_ms := FLUID_TIMESTEP_MS - scheduler.accumulated_ms;
            wait_ms := cast(s32) clamp(remaining_ms, 1.0, 4.0);
            wgpuInstanceProcessEvents(app.instance);
            sleep_milliseconds(wait_ms);
            continue;
        }

        frame := Fluid_Frame.{ fluid = *fluid, simulate = simulate, width = width, height = height };
        outcome := tgpu.canvasDrawFrame(*fluid.canvas, fluid_canvas_submit, *frame);

        // A submitted simulation is acknowledged even if presentation afterwards fails.
        if frame.submitted && simulate fluid_scheduler_presented(*scheduler, true);

        wgpuInstanceProcessEvents(app.instance);

        if outcome == .FAILED return false;

        if outcome == .SKIPPED {
            sleep_milliseconds(1);
            continue;
        }

        redraw = false;
        frames += 1;
    }

    print("fluid-atomics: drew % frames, % ticks, % copies, % bytes copied, % idle loops\n",
          frames, fluid.ticks, fluid.copies, fluid.copied_bytes, idle_iterations);
    return true;
}
