#import "Basic";
#import "Input";
#import "Extensions/WebGPU";
support :: #import "Example_Support";
#load "scenegraph.jai";
#load "input.jai";

main :: () {
    args := get_command_line_arguments();
    defer free(args.data);
    frame_limit: s32;
    index := 1;
    while index < args.count {
        if args[index] != "--frames" || index + 1 >= args.count {
            print("usage: ogpu_scenegraph [--frames N]\n");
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
    app, opened := support.open_window("OGPU SceneGraph");
    if !opened return false;
    defer support.close_window(*app);
    queue := wgpuDeviceGetQueue(app.device);
    defer wgpuQueueRelease(queue);
    graph: Scene_Graph;
    defer deinit(*graph);
    width, height := webgpu_window_size(app.window);
    seed, _ := to_nanoseconds(current_time_monotonic());
    if !init(*graph, .{
        device = app.device, queue = queue,
        surface = .{ window = app.window, surface = app.surface, adapter = app.adapter },
    }, width, height, cast(u32) (seed & 0xffff_ffff)) return false;

    input: Scene_Input;
    defer array_free(input.events);
    clock: support.Frame_Clock;
    frames := 0;
    while frame_limit == 0 || frames < frame_limit {
        support.pointer_update_window_events(app.window, *input.native_drag, events = *input.events, ordered_wheel = true);
        quit := false;
        for events_this_frame {
            if it.type == .QUIT quit = true;
            if it.type == .KEYBOARD && it.key_pressed && it.key_code == .ESCAPE quit = true;
        }
        if quit break;

        status := ogpu.renderer_refresh(*graph.renderer);
        if status == .DRAWN {
            width = ogpu.renderer_width(*graph.renderer);
            height = ogpu.renderer_height(*graph.renderer);
            if !handle_resize(*graph, width, height) return false;
        } else if status == .SUSPENDED {
            handle_resize(*graph, 0, 0);
        }
        for event: input.events scene_pointer_event(*input, *graph.orbit, event, cast(float) height);
        elapsed, delta := support.clock_tick(*clock);
        ogpu.renderer_set_time(*graph.renderer, elapsed, delta);
        if status == .DRAWN status = update(*graph);
        wgpuInstanceProcessEvents(app.instance);
        if status == .FAILED || status == .DEVICE_LOST return false;
        if status == .REBUILD_REQUIRED ogpu.renderer_surface_rebuild_complete(*graph.renderer);
        if status != .DRAWN {
            sleep_milliseconds(16);
            continue;
        }
        frames += 1;
    }
    print("ogpu scenegraph: % meshes, drew % frames, % passes, % submits, % presents\n",
          graph.shape_count, frames, graph.renderer.passes, graph.renderer.submits, graph.renderer.presents);
    return true;
}
