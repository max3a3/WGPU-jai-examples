// Windowed 3D fish. Build with:
//   jaic -import_dir modules examples/3d-fish/main.jai -exe 3d_fish
//
// A GPU school of fish over a textured ocean floor. Drag moves the camera target around a fixed eye,
// hovering repels the fish near the pointer, R randomizes the school, and Escape or closing quits.
#import "Basic";
#import "Window_Creation";
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";
#load "params.jai";
#load "schemas.jai";
#load "tgsl-helpers.jai";
#load "compute.jai";
#load "render.jai";
#load "load-model.jai";
#load "scene.jai";

main :: () {
    args := get_command_line_arguments();
    frame_limit: s32;
    timings := false;

    index := 1;

    while index < args.count {
        if args[index] == "--timings" {
            timings = true;
            index += 1;
            continue;
        }

        if args[index] != "--frames" || index + 1 >= args.count {
            print("usage: 3d_fish [--frames N] [--timings]\n");
            exit(2);
        }

        count, valid, remainder := string_to_int(args[index + 1]);

        if !valid || remainder.count != 0 || count < 0 || count > 0x7fff_ffff {
            print("usage: 3d_fish [--frames N] [--timings]\n");
            exit(2);
        }

        frame_limit = cast(s32) count;
        index += 2;
    }

    if !run_window(frame_limit, timings) exit(1);
}

Fish_Canvas_Frame :: struct {
    root: *tgpu.Root;
    scene: *Fish_Scene;
    now_ms, delta_ms: float;
}

fish_canvas_submit :: (view: WGPUTextureView, userdata: *void) -> bool {
    frame := cast(*Fish_Canvas_Frame) userdata;
    return fish_record_step(frame.root, frame.scene, view, frame.now_ms, frame.delta_ms, true);
}

fish_time_seed :: () -> float {
    now_ns, valid := to_nanoseconds(current_time_monotonic());
    if !valid return 0.5;
    return cast(float) ((now_ns / 1_000_000) % 10_000) / 10_000.0;
}

// Polls the window and consumes the ordered pointer batch. Camera drags use client pixels; the ray
// uses drawable pixels and the current client size.
fish_input_frame :: (input: *Fish_Input, window: Window_Type, root: *tgpu.Root, scene: *Fish_Scene,
                     drawable_width, drawable_height: s32) -> bool {
    support.pointer_update_window_events(window, *input.drag, null, *input.events);

    client_width := cast(float) drawable_width;
    client_height := cast(float) drawable_height;
    _, _, measured_width, measured_height, measured := get_dimensions(window, false);

    if measured && measured_width > 0 && measured_height > 0 {
        client_width = cast(float) measured_width;
        client_height = cast(float) measured_height;
    }

    return fish_apply_pointer_events(input, root, scene, client_width, client_height,
                                     drawable_width, drawable_height);
}

fish_wait_queue :: (instance: WGPUInstance, queue: WGPUQueue) {
    done := false;
    info: WGPUQueueWorkDoneCallbackInfo;
    info.mode = .AllowProcessEvents;
    info.callback = (status: WGPUQueueWorkDoneStatus, message: WGPUStringView,
                     userdata1: *void, userdata2: *void) #c_call {
        if userdata1 { (cast(*bool) userdata1).* = true; }
    };
    info.userdata1 = *done;
    wgpuQueueOnSubmittedWorkDone(queue, info);
    webgpu_wait(instance, *done);
}

fish_now_ns :: () -> s64 {
    ns, valid := to_nanoseconds(current_time_monotonic());
    return ifx valid then ns else 0;
}

fish_round3 :: (value: float) -> float {
    return floor(value * 1000.0 + 0.5) / 1000.0;
}

// Optional pass timing: regular frame, compute-only and render-only runs, each submitted and waited
// so the reported total includes GPU execution. CPU is the recording/submission call itself.
fish_run_timings :: (instance: WGPUInstance, root: *tgpu.Root, scene: *Fish_Scene,
                     frames: s32, width, height: s32) -> bool {
    target, target_ok := tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = scene.renderer.format,
        usage = .RenderAttachment,
        label = "3d fish timing target",
    });

    if !target_ok return false;

    defer tgpu.release(*target);

    scene.speed_multiplier = 1.0;

    if !fish_upload_camera(root, scene) return false;

    if !fish_record_step(root, scene, target.native_view, 0.0, 16.0, true) return false;
    fish_wait_queue(instance, root.queue);

    // Regular frame: two time writes, compute, floor and fish render.
    cpu_ns, total_ns: s64;

    for frame: 0..frames - 1 {
        start := fish_now_ns();
        if !fish_record_step(root, scene, target.native_view, cast(float) frame * 16.0, 16.0, true) return false;
        middle := fish_now_ns();
        fish_wait_queue(instance, root.queue);
        cpu_ns += middle - start;
        total_ns += fish_now_ns() - start;
    }

    print("timings: regular % frames, CPU % ms/frame, GPU-complete % ms/frame\n",
          frames, fish_round3(cast(float) cpu_ns / 1_000_000.0 / cast(float) frames),
          fish_round3(cast(float) total_ns / 1_000_000.0 / cast(float) frames));

    // Compute-only: one dispatch and one submit.
    cpu_ns = 0;
    total_ns = 0;

    for frame: 0..frames - 1 {
        start := fish_now_ns();
        if !fish_record_compute_only(root, scene, cast(float) frame * 16.0, 16.0) return false;
        middle := fish_now_ns();
        fish_wait_queue(instance, root.queue);
        cpu_ns += middle - start;
        total_ns += fish_now_ns() - start;
    }

    print("timings: compute % frames, CPU % ms/frame, GPU-complete % ms/frame\n",
          frames, fish_round3(cast(float) cpu_ns / 1_000_000.0 / cast(float) frames),
          fish_round3(cast(float) total_ns / 1_000_000.0 / cast(float) frames));

    // Render-only: floor and fish with the last simulated source.
    cpu_ns = 0;
    total_ns = 0;

    for frame: 0..frames - 1 {
        start := fish_now_ns();
        if !fish_record_redraw(root, scene, target.native_view) return false;
        middle := fish_now_ns();
        fish_wait_queue(instance, root.queue);
        cpu_ns += middle - start;
        total_ns += fish_now_ns() - start;
    }

    print("timings: render % frames, CPU % ms/frame, GPU-complete % ms/frame\n",
          frames, fish_round3(cast(float) cpu_ns / 1_000_000.0 / cast(float) frames),
          fish_round3(cast(float) total_ns / 1_000_000.0 / cast(float) frames));

    return true;
}

run_window :: (frame_limit: s32, timings := false) -> bool {
    app, opened := support.open_window("3D Fish");
    if !opened return false;
    defer support.close_window(*app);

    root, root_ok := tgpu.initFromDevice(app.device);
    if !root_ok return false;
    defer tgpu.destroy(*root);

    canvas, canvas_ok := tgpu.configureContext(*root, .{
        window = app.window,
        surface = app.surface,
        adapter = app.adapter,
        alpha_mode = .Premultiplied,
    });
    if !canvas_ok return false;

    format := tgpu.contextFormat(*canvas);
    width := tgpu.contextWidth(*canvas);
    height := tgpu.contextHeight(*canvas);

    wgpuDevicePushErrorScope(app.device, .Validation);
    scene, scene_ok := fish_create(*root, format, FISH_AMOUNT, width, height);
    error_type, message := webgpu_pop_error_scope(app.instance, app.device);

    if !scene_ok || error_type != .NoError {
        log_error("3d fish: scene creation failed: % %", error_type, message);
        if scene_ok fish_release(*scene);
        return false;
    }

    defer fish_release(*scene);

    if !fish_reset(*root, *scene, fish_time_seed(), 0.0) return false;

    width = tgpu.contextWidth(*canvas);
    height = tgpu.contextHeight(*canvas);

    print("3d fish: % x %, % fish, surface format %, present mode %, alpha mode %\n",
          width, height, scene.fish_count, tgpu.contextFormat(*canvas),
          tgpu.contextPresentMode(*canvas), tgpu.contextAlphaMode(*canvas));

    clock: support.Frame_Clock;
    input := Fish_Input.{};
    defer array_free(input.events);
    frames := 0;
    start_ns, start_valid := to_nanoseconds(current_time_monotonic());

    if timings {
        count := ifx frame_limit > 0 then frame_limit else cast(s32) 30;
        return fish_run_timings(app.instance, *root, *scene, count, width, height);
    }

    while frame_limit == 0 || frames < frame_limit {
        now_seconds, delta_seconds := support.clock_tick(*clock);

        if !fish_input_frame(*input, app.window, *root, *scene, width, height) return false;

        if input.quit break;

        if input.reset_requested {
            input.reset_requested = false;
            if !fish_reset(*root, *scene, fish_time_seed(), now_seconds) return false;
        }

        // Deliver native callbacks even on frames that do not draw.
        wgpuInstanceProcessEvents(app.instance);

        current_width, current_height, size_status := tgpu.contextRefreshSize(*canvas, *root);

        if size_status == .SUSPENDED {
            // Rebase so the first frame after restore does not simulate a huge delta.
            clock.last_ns = -1;
            sleep_milliseconds(16);
            continue;
        }

        if size_status == .FAILED return false;

        if size_status == .REBUILD_REQUIRED {
            if !fish_rebuild_format(*root, *scene, tgpu.contextFormat(*canvas)) return false;

            tgpu.contextRebuildComplete(*canvas);
            continue;
        }

        if current_width != scene.renderer.depth_width || current_height != scene.renderer.depth_height {
            if !fish_resize(*root, *scene, current_width, current_height) return false;

            // Recompute the retained ray for the new drawable extent and projection.
            if !fish_refresh_ray(*root, *scene, *input, current_width, current_height) return false;
        }

        width = current_width;
        height = current_height;

        // A sample collected while the drawable was suspended is uploaded once extents return.
        if input.ray_pending {
            if !fish_refresh_ray(*root, *scene, *input, current_width, current_height) return false;
        }

        if !fish_update_preset(*root, *scene, now_seconds) return false;

        frame: Fish_Canvas_Frame;
        frame.root = *root;
        frame.scene = *scene;
        frame.now_ms = now_seconds * 1000.0;
        frame.delta_ms = delta_seconds * 1000.0;

        status := tgpu.canvasDrawFrame(*canvas, fish_canvas_submit, *frame);

        if status == .FAILED return false;

        if status == .SKIPPED {
            sleep_milliseconds(1);
            continue;
        }

        frames += 1;
    }

    end_ns, end_valid := to_nanoseconds(current_time_monotonic());
    elapsed_ms: float;

    if start_valid && end_valid && end_ns > start_ns {
        elapsed_ms = cast(float) (end_ns - start_ns) / 1_000_000.0;
    }

    if frames > 0 {
        print("3d fish: drew % frames in % ms (%, % ms/frame)\n", frames, elapsed_ms,
              cast(s32) elapsed_ms, elapsed_ms / cast(float) frames);
    } else {
        print("3d fish: drew 0 frames\n");
    }

    return true;
}
