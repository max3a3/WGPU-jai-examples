// Native compute frustum culling client: window/device ownership, ordered input and frame loop.

#import "Basic";
#import "Input";
#import "Window_Creation";
#import "Extensions/WebGPU";
support :: #import "Example_Support";
ogpu :: #import "OGPU";
#load "compute_frustum_culling.jai";
#load "input.jai";

main :: () {
    args := get_command_line_arguments();
    defer free(args.data);

    frame_limit: s32;
    index := 1;

    while index < args.count {
        if args[index] != "--frames" || index + 1 >= args.count {
            print("usage: ogpu_culling [--frames N]\n");
            exit(2);
        }
        count, valid, remainder := string_to_int(args[index + 1]);
        if !valid || remainder.count != 0 || count < 0 || count > 0x7fff_ffff exit(2);
        frame_limit = cast(s32) count;
        index += 2;
    }

    if !run_window(frame_limit) exit(1);
}

run_window :: (frame_limit: s32) -> bool {
    app, opened := support.open_window("OGPU Compute Frustum Culling");
    if !opened return false;
    defer support.close_window(*app);

    queue := wgpuDeviceGetQueue(app.device);
    defer wgpuQueueRelease(queue);

    client: Cull_Client;
    defer deinit(*client);

    width, height := webgpu_window_size(app.window);
    now_ns, time_ok := to_nanoseconds(current_time_monotonic());
    seed: u32 = CULL_FALLBACK_SEED;
    if time_ok seed = cull_seed_from_ms(cast(u64) (now_ns / 1_000_000));

    if !init(*client, .{
        device = app.device, queue = queue,
        surface = .{ window = app.window, surface = app.surface, adapter = app.adapter },
    }, width, height, seed) return false;

    input: Culling_Input;
    defer array_free(input.events);
    clock: support.Frame_Clock;
    loss_generation := support.device_lost_generation;
    frames := 0;

    while frame_limit == 0 || frames < frame_limit {
        support.pointer_update_window_events(app.window, *input.native_drag, events = *input.events,
                                             ordered_wheel = true);

        quit := false;
        for events_this_frame {
            if it.type == .QUIT quit = true;
            if it.type == .KEYBOARD && it.key_pressed && it.key_code == .ESCAPE quit = true;
            if it.type == .WINDOW && it.window_event_type == .LOST_FOCUS
                culling_clear_gesture(*input);
        }
        if quit break;

        _, _, client_width, client_height, client_ok := get_dimensions(app.window, false);
        valid_extent := client_ok && client_width > 0 && client_height > 0;
        for event: input.events culling_pointer_event(*input, *client.orbit, event,
                                                      cast(float) max(client_height, 1),
                                                      valid_extent);

        wgpuInstanceProcessEvents(app.instance);

        // A loss reported by the shared callback stops the owner before another frame records.
        if support.device_lost_generation != loss_generation {
            ogpu.renderer_report_device_lost(*client.renderer);
            return false;
        }

        status := ogpu.renderer_refresh(*client.renderer);
        if status == .DRAWN {
            width = ogpu.renderer_width(*client.renderer);
            height = ogpu.renderer_height(*client.renderer);
            if !handle_resize(*client, width, height) return false;
        } else if status == .SUSPENDED {
            handle_resize(*client, 0, 0);
        }

        elapsed, delta := support.clock_tick(*clock);
        ogpu.renderer_set_time(*client.renderer, elapsed, delta);

        if status == .DRAWN status = update(*client, elapsed);
        wgpuInstanceProcessEvents(app.instance);

        if status == .FAILED || status == .DEVICE_LOST return false;
        if status == .REBUILD_REQUIRED ogpu.renderer_surface_rebuild_complete(*client.renderer);

        if status != .DRAWN {
            sleep_milliseconds(16);
            continue;
        }

        frames += 1;
    }

    print("ogpu culling: % instances, drew % frames, % passes, % submits, % presents, % draws, % indirect, % indexed, % vertex, % cull dispatches, updates %, per-draw uploads %, bytes %\n",
          CULL_NUM, frames, client.renderer.passes, client.renderer.submits,
          client.renderer.presents, client.renderer.draws, client.renderer.indirect_draws,
          client.renderer.indexed_draws, client.renderer.vertex_draws,
          client.cull_kernel.dispatches, client.updates,
          client.renderer.per_draw.upload_calls, client.renderer.per_draw.uploaded_bytes);
    return true;
}
