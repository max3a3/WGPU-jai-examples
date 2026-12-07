// Native SortTransparency client: window/device ownership, ordered input and the update loop.

#import "Basic";
#import "Input";
#import "Window_Creation";
#import "Extensions/WebGPU";
support :: #import "Example_Support";
ogpu :: #import "OGPU";
#load "sort_transparency.jai";
#load "input.jai";

main :: () {
    args := get_command_line_arguments();
    defer free(args.data);

    frame_limit: s32;
    index := 1;

    while index < args.count {
        if args[index] != "--frames" || index + 1 >= args.count {
            print("usage: ogpu_transparency [--frames N]\n");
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
    app, opened := support.open_window("OGPU Transparency");
    if !opened return false;
    defer support.close_window(*app);

    queue := wgpuDeviceGetQueue(app.device);
    defer wgpuQueueRelease(queue);

    client: Sort_Transparency;
    defer deinit(*client);

    width, height := webgpu_window_size(app.window);
    now_ns, time_ok := to_nanoseconds(current_time_monotonic());
    seed: u32 = TRANSPARENCY_FALLBACK_SEED;
    if time_ok seed = transparency_seed_from_ms(cast(u64) (now_ns / 1_000_000));

    if !init(*client, .{
        device = app.device, queue = queue,
        surface = .{ window = app.window, surface = app.surface, adapter = app.adapter },
    }, width, height, seed) return false;

    input: Transparency_Input;
    defer array_free(input.events);
    clock: support.Frame_Clock;
    frames := 0;

    while frame_limit == 0 || frames < frame_limit {
        support.pointer_update_window_events(app.window, *input.native_drag, events = *input.events,
                                             ordered_wheel = true);

        quit := false;
        for events_this_frame {
            if it.type == .QUIT quit = true;
            if it.type == .KEYBOARD && it.key_pressed && it.key_code == .ESCAPE quit = true;
            if it.type == .WINDOW && it.window_event_type == .LOST_FOCUS
                transparency_clear_gesture(*input);
        }
        if quit break;

        _, _, client_width, client_height, client_ok := get_dimensions(app.window, false);
        valid_extent := client_ok && client_width > 0 && client_height > 0;
        for event: input.events transparency_pointer_event(*input, *client.orbit, event,
                                                           cast(float) max(client_height, 1),
                                                           valid_extent);

        wgpuInstanceProcessEvents(app.instance);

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

        if status == .DRAWN status = update(*client);
        wgpuInstanceProcessEvents(app.instance);

        if status == .FAILED || status == .DEVICE_LOST return false;
        if status == .REBUILD_REQUIRED ogpu.renderer_surface_rebuild_complete(*client.renderer);

        if status != .DRAWN {
            sleep_milliseconds(16);
            continue;
        }

        frames += 1;
    }

    print("ogpu transparency: % leaves, drew % frames, % passes, % submits, % presents, % draws, % pipeline misses, queue %, prepared %, failures %, updates %, per-draw uploads %, bytes %, pipeline sets %, group sets %, vertex sets %, index sets %\n",
          client.leaves.count, frames, client.renderer.passes, client.renderer.submits,
          client.renderer.presents, client.renderer.draws, client.renderer.pipelines.misses,
          client.renderer.queue.count, client.renderer.prepared.count,
          client.renderer.pipelines.failures, client.updates,
          client.renderer.per_draw.upload_calls, client.renderer.per_draw.uploaded_bytes,
          client.renderer.pipeline_sets, client.renderer.bind_group_sets,
          client.renderer.vertex_buffer_sets, client.renderer.index_buffer_sets);
    return true;
}
