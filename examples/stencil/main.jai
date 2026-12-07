// Windowed stencil. Build with:
//   jaic -import_dir modules examples/stencil/main.jai -exe stencil
//
// A fixed triangle writes stencil reference value 1; a triangle rotating at 90 degrees per second
// draws its UV gradient only where it overlaps that mask. Escape or closing the window quits.
#import "Basic";
#import "Math";
#import "Input";
#import "Extensions/WebGPU";
support :: #import "Example_Support";
#load "stencil.jai";

main :: () {
    args := get_command_line_arguments();
    frame_limit: s32;

    index := 1;

    while index < args.count {
        if args[index] != "--frames" || index + 1 >= args.count {
            print("usage: stencil [--frames N]\n");
            exit(2);
        }

        count, valid, remainder := string_to_int(args[index + 1]);

        if !valid || remainder.count != 0 || count < 0 || count > 0x7fff_ffff {
            print("usage: stencil [--frames N]\n");
            exit(2);
        }

        frame_limit = cast(s32) count;
        index += 2;
    }

    if !run_window(frame_limit) exit(1);
}

run_window :: (frame_limit: s32) -> bool {
    app, opened := support.open_window("TypeGPU stencil");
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
    scene, scene_ok := stencil_create(*root, format);
    if !scene_ok return false;
    defer stencil_release(*scene);

    width := tgpu.contextWidth(*canvas);
    height := tgpu.contextHeight(*canvas);

    if width > 0 && height > 0 {
        if !stencil_resize(*root, *scene, width, height) return false;
    }

    print("stencil: % x %, surface format %, present mode %, alpha mode %\n",
          width, height, tgpu.contextFormat(*canvas), tgpu.contextPresentMode(*canvas),
          tgpu.contextAlphaMode(*canvas));

    clock: support.Frame_Clock;
    frames := 0;

    while frame_limit == 0 || frames < frame_limit {
        support.poll_events();

        quit := false;

        for events_this_frame {
            if it.type == .QUIT quit = true;
            if it.type == .KEYBOARD && it.key_pressed && it.key_code == .ESCAPE quit = true;
        }

        if quit break;

        // Deliver native callbacks even on frames that do not draw.
        wgpuInstanceProcessEvents(app.instance);

        current_width, current_height, size_status := tgpu.contextRefreshSize(*canvas, *root);

        if size_status == .SUSPENDED {
            sleep_milliseconds(16);
            continue;
        }

        if size_status == .FAILED return false;

        if size_status == .REBUILD_REQUIRED {
            if !stencil_rebuild_color_pipeline(*root, *scene, tgpu.contextFormat(*canvas)) return false;

            tgpu.contextRebuildComplete(*canvas);
            continue;
        }

        // A new positive extent replaces the mask; the clock keeps running across the resize.
        if current_width != scene.width || current_height != scene.height {
            if !stencil_resize(*root, *scene, current_width, current_height) return false;
        }

        width = current_width;
        height = current_height;

        elapsed_seconds, _ := support.clock_tick(*clock);

        if !stencil_write_angle(*root, *scene, elapsed_seconds * PI * 0.5) return false;

        target: tgpu.Color_Attachment;
        target.context = *canvas;
        target.clear_value = STENCIL_CLEAR;

        outcome := stencil_render(*scene, target, width, height);

        if outcome == .Failed return false;

        if outcome == .Skipped {
            sleep_milliseconds(1);
            continue;
        }

        frames += 1;
    }

    print("stencil: drew % frames\n", frames);

    return true;
}
