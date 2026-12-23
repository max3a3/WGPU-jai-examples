// Windowed MicroUI circle. Build with:
//   jaic -import_dir modules examples/ui-example/main.jai -exe .build/ui-example.exe
//
// Click Red/Green (or press R/G) to change the circle. Drag the title bar to
// move the window; its close box hides it and W reopens it. Escape quits.
#import "Basic";
#import "Input";
#import "Extensions/WebGPU";
support :: #import "Example_Support";
tgpu :: #import "T_WGPU";
#load "scene.jai";

#if OS == .WASM {
#load "../browser_panel.jai";
main :: () {
    if !run_browser() exit(1);
}

run_browser_scene :: (instance: WGPUInstance, device: WGPUDevice, surface: WGPUSurface,
                      root: *tgpu.Root, canvas: *tgpu.Canvas_Context) -> bool {
    scene, ok := ui_example_create_checked(instance, device, root, tgpu.contextFormat(canvas));
    if !ok return false;
    defer ui_example_release(*scene);

    while true {
        mark := get_temporary_storage_mark();
        defer set_temporary_storage_mark(mark);
        support.poll_events();
        if ui_process_keys(*scene.ui) break;
        wgpuInstanceProcessEvents(instance);
        width, height, status := tgpu.contextRefreshSize(canvas, root);
        if status == .FAILED return false;
        if status == .REBUILD_REQUIRED {
            if !ui_example_rebuild_checked(instance, device, root, *scene, tgpu.contextFormat(canvas)) return false;
            tgpu.contextRebuildComplete(canvas);
        } else if status != .SUSPENDED {
            outcome := ui_example_render(root, *scene, width, height, canvas = canvas);
            if outcome == .Failed return false;
            if outcome == .Drawn continue;
        }
        webgpu_present(surface);
    }
    return true;
}
} else {
main :: () {
    args := get_command_line_arguments();
    frame_limit: s32;

    index := 1;

    while index < args.count {
        if args[index] != "--frames" || index + 1 >= args.count {
            print("usage: ui-example [--frames N]\n");
            exit(2);
        }

        count, valid, remainder := string_to_int(args[index + 1]);
        if !valid || remainder.count != 0 || count < 0 || count > 0x7fff_ffff {
            print("usage: ui-example [--frames N]\n");
            exit(2);
        }

        frame_limit = cast(s32) count;
        index += 2;
    }

    if !run_window(frame_limit) exit(1);
}

run_window :: (frame_limit: s32) -> bool {
    app, opened := support.open_window("TypeGPU ui-example");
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

    scene, scene_ok := ui_example_create_checked(app.instance, app.device, *root, tgpu.contextFormat(*canvas));
    if !scene_ok return false;
    defer ui_example_release(*scene);

    drag := support.Pointer_Drag.{ allowed_buttons = support.POINTER_LEFT };
    pointer_events: [..] support.Pointer_Event;
    defer array_free(pointer_events);

    device_lost_at_start := support.device_lost_generation;
    frames := 0;

    print("ui-example: % x %, surface format %\n",
          tgpu.contextWidth(*canvas), tgpu.contextHeight(*canvas), tgpu.contextFormat(*canvas));

    while frame_limit == 0 || frames < frame_limit {
        // One scratch mark per iteration: input evaluations copy label
        // strings into temporary storage, and suspended or failed
        // iterations must rewind it just like drawn ones.
        mark := get_temporary_storage_mark();
        defer set_temporary_storage_mark(mark);

        support.pointer_update_window_events(app.window, *drag, events = *pointer_events,
                                              ordered_wheel = true);

        if ui_process_keys(*scene.ui) break;
        ui_apply_events(*scene.ui, pointer_events);

        wgpuInstanceProcessEvents(app.instance);
        if support.device_lost_generation != device_lost_at_start {
            log_error("ui-example: the WebGPU device was lost");
            return false;
        }

        width, height, size_status := tgpu.contextRefreshSize(*canvas, *root);

        if size_status == .SUSPENDED {
            sleep_milliseconds(16);
            continue;
        }

        if size_status == .FAILED return false;

        if size_status == .REBUILD_REQUIRED {
            rebuilt := ui_example_rebuild_checked(app.instance, app.device, *root, *scene, tgpu.contextFormat(*canvas));
            if !rebuilt return false;
            tgpu.contextRebuildComplete(*canvas);
            continue;
        }

        outcome := ui_example_render(*root, *scene, width, height, canvas = *canvas);
        wgpuInstanceProcessEvents(app.instance);

        if support.device_lost_generation != device_lost_at_start {
            log_error("ui-example: the WebGPU device was lost");
            return false;
        }

        if outcome == .Failed return false;

        if outcome == .Skipped {
            sleep_milliseconds(1);
            continue;
        }

        frames += 1;
    }

    print("ui-example: drew % frames\n", frames);
    return true;
}
}

ui_process_keys :: (ui: *Ui_State) -> bool {
    for events_this_frame {
        if it.type == .QUIT return true;
        if it.type != .KEYBOARD || !it.key_pressed continue;
        if it.key_code == .ESCAPE return true;
        if it.key_code == cast(support.Input.Key_Code) #char "R" ui_select(ui, .Red);
        if it.key_code == cast(support.Input.Key_Code) #char "G" ui_select(ui, .Green);
        if it.key_code == cast(support.Input.Key_Code) #char "W" ui_reopen(ui);
    }
    return false;
}
