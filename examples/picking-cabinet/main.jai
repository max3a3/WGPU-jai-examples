// Windowed picking cabinet. Build with:
//   jaic -import_dir modules examples/picking-cabinet/main.jai -exe picking_cabinet
//
// Primary drag orbits, Shift or middle drag translates the camera, the wheel zooms, F frames the selection,
// a click picks the frontmost mesh and Escape or closing the window quits.
#import "Basic";
#import "Math";
#import "Input";
#import "Window_Creation";
#import "Extensions/WebGPU";
support :: #import "Example_Support";
tgpu :: #import "T_WGPU";
#load "scene.jai";
#load "render.jai";
#load "input.jai";

main :: () {
    args := get_command_line_arguments();
    frame_limit: s32;

    index := 1;

    while index < args.count {
        if args[index] != "--frames" || index + 1 >= args.count {
            print("usage: picking_cabinet [--frames N]\n");
            exit(2);
        }

        count, valid, remainder := string_to_int(args[index + 1]);

        if !valid || remainder.count != 0 || count < 0 || count > 0x7fff_ffff {
            print("usage: picking_cabinet [--frames N]\n");
            exit(2);
        }

        frame_limit = cast(s32) count;
        index += 2;
    }

    if !run_window(frame_limit) exit(1);
}

Cabinet_Canvas_Frame :: struct {
    root: *tgpu.Root;
    renderer: *Cabinet_Renderer;
    scene: Cabinet_Scene;
    pick: *Cabinet_Pick_Request;
}

cabinet_canvas_submit :: (view: WGPUTextureView, userdata: *void) -> bool {
    frame := cast(*Cabinet_Canvas_Frame) userdata;
    return cabinet_record_frame(frame.root, frame.renderer, frame.scene, view, frame.pick);
}

run_window :: (frame_limit: s32) -> bool {
    app, opened := support.open_window("TypeGPU picking cabinets");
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
    scene := cabinet_source_scene();
    renderer, renderer_ok := cabinet_create_renderer(*root, scene, format);
    if !renderer_ok return false;

    staging_desc: WGPUBufferDescriptor;
    staging_desc.size = 256;
    staging_desc.usage = .MapRead | .CopyDst;
    staging := wgpuDeviceCreateBuffer(app.device, *staging_desc);

    if !staging {
        log_error("picking cabinet: could not create the pick staging buffer");
        return false;
    }

    pick_state := Cabinet_Pick_State.{};
    pick_state.buffer = staging;
    renderer.pick = *pick_state;

    defer cabinet_shutdown(app.instance, *renderer, *pick_state);

    width := tgpu.contextWidth(*canvas);
    height := tgpu.contextHeight(*canvas);

    if width > 0 && height > 0 {
        if !cabinet_recreate_targets(*root, *renderer, width, height) return false;
    }

    if !cabinet_write_objects(*root, *renderer, scene) return false;

    aspect := ifx width > 0 && height > 0 then cast(float) width / cast(float) height else 1;
    camera := cabinet_orbit_camera(aspect);
    camera_dirty := true;

    input := Cabinet_Input.{};
    clock: support.Frame_Clock;
    has_request := false;
    pending_click := false;
    click_client_x, click_client_y: float;
    token: u64;
    generation: u64;
    request: Cabinet_Pick_Request;
    frames := 0;
    dirty := true;

    print("picking cabinet: % x %, surface format %, present mode %, alpha mode %\n",
          width, height, tgpu.contextFormat(*canvas), tgpu.contextPresentMode(*canvas),
          tgpu.contextAlphaMode(*canvas));

    while frame_limit == 0 || frames < frame_limit {
        client_width, client_height: s32;
        _, _, measured_width, measured_height, client_ok := get_dimensions(app.window, false);

        if client_ok {
            client_width = measured_width;
            client_height = measured_height;
        } else {
            client_width = width;
            client_height = height;
        }

        now_seconds, _ := support.clock_tick(*clock);
        update := cabinet_input_frame(*input, app.window, *camera, now_seconds);

        if update.camera_changed {
            token += 1;
            has_request = false;
            camera_dirty = true;
            dirty = true;
        }

        if update.clicked {
            pending_click = true;
            click_client_x = update.click_x;
            click_client_y = update.click_y;
        }

        if update.quit break;

        // Deliver map callbacks even when no frame is due.
        wgpuInstanceProcessEvents(app.instance);

        current_width, current_height, size_status := tgpu.contextRefreshSize(*canvas, *root);

        if size_status == .SUSPENDED {
            wgpuInstanceProcessEvents(app.instance);
            sleep_milliseconds(16);
            continue;
        }

        if size_status == .FAILED return false;

        if size_status == .REBUILD_REQUIRED {
            new_format := tgpu.contextFormat(*canvas);

            if !cabinet_rebuild_pipelines(*root, *renderer, new_format) return false;

            tgpu.contextRebuildComplete(*canvas);
            token += 1;
            has_request = false;
            camera_dirty = true;
            dirty = true;
            continue;
        }

        if renderer.targets.width != current_width || renderer.targets.height != current_height {
            generation += 1;
            token += 1;
            has_request = false;
            pending_click = false;

            if !cabinet_recreate_targets(*root, *renderer, current_width, current_height) return false;

            camera_dirty = true;
            dirty = true;
        }

        width = current_width;
        height = current_height;
        aspect = cast(float) width / cast(float) height;
        previous_aspect := camera.aspect;
        support.orbit_set_aspect(*camera, aspect);
        if camera.aspect != previous_aspect camera_dirty = true;

        // Frame with the refreshed aspect, and treat the move as invalidating a queued click.
        if update.frame_requested && cabinet_frame_selection(scene, *camera) {
            token += 1;
            has_request = false;
            pending_click = false;
            camera_dirty = true;
            dirty = true;
        }

        // Resolve the last valid click only after the drawable refresh.
        if pending_click {
            x, y, pixel_ok := cabinet_pick_pixel(cast(s64) floor(click_client_x),
                                                 cast(s64) floor(click_client_y),
                                                 cast(s64) client_width, cast(s64) client_height,
                                                 cast(s64) width, cast(s64) height);
            pending_click = false;

            if pixel_ok {
                token += 1;
                request = .{ token = token, generation = generation, x = x, y = y };
                has_request = true;
                dirty = true;
            }
        }

        // A resize, rebuild or camera move above already advanced the token or generation.
        if pick_state.pending {
            id: u32;
            finished, pick_ok := cabinet_finish_pick(*renderer, *id);

            if finished && pick_ok && cabinet_pick_current(pick_state, token, generation) {
                if cabinet_apply_pick(*scene, id) {
                    if scene.selected_node >= 0 print("picking cabinet: selected '%'\n", scene.nodes[scene.selected_node].name);
                    else print("picking cabinet: nothing selected\n");
                    dirty = true;
                }
            }
        }

        if camera_dirty {
            view_projection := multiply(camera.projection, support.orbit_view(camera));
            if !cabinet_write_camera(*root, *renderer, view_projection) return false;
            camera_dirty = false;
        }

        // A finite run deliberately draws N successful frames.
        if frame_limit != 0 && frames < frame_limit dirty = true;

        if !dirty {
            wgpuInstanceProcessEvents(app.instance);
            sleep_milliseconds(2);
            continue;
        }

        request_ptr: *Cabinet_Pick_Request = null;
        if has_request && !pick_state.pending request_ptr = *request;

        frame_ctx: Cabinet_Canvas_Frame;
        frame_ctx.root = *root;
        frame_ctx.renderer = *renderer;
        frame_ctx.scene = scene;
        frame_ctx.pick = request_ptr;

        status := tgpu.canvasDrawFrame(*canvas, cabinet_canvas_submit, *frame_ctx);

        if status == .DRAWN {
            if request_ptr has_request = false;
            renderer.presents += 1;
            dirty = false;
            frames += 1;
        } else if status == .FAILED {
            return false;
        }

        // A skipped acquire keeps the dirty work and the queued request pending.
        if status == .SKIPPED sleep_milliseconds(1);
    }

    print("picking cabinet: drew % frames, % picks mapped\n", frames, renderer.maps);

    return true;
}

#scope_file

cabinet_shutdown :: (instance: WGPUInstance, renderer: *Cabinet_Renderer, pick: *Cabinet_Pick_State) {
    cabinet_complete_pending_pick(instance, renderer);

    if pick.buffer {
        wgpuBufferRelease(pick.buffer);
        pick.buffer = null;
    }

    cabinet_release_renderer(renderer);
}
