// Cubemap Reflection native client: window/device ownership, startup controls and the frame loop.

#import "Basic";
#import "Math";
#import "Input";
#import "Window_Creation";
#import "Extensions/WebGPU";
#load "scene.jai";
#load "input.jai";

USAGE :: "usage: cubemap_reflection [--frames N] [--subdivisions 0..10] [--smooth] [--env city|campsite|beach|chapel] [--ambient R,G,B] [--diffuse R,G,B] [--specular R,G,B] [--shininess F] [--reflectivity F]\n";

main :: () {
    args := get_command_line_arguments();
    defer free(args.data);

    frame_limit: s32;
    options: Scene_Options;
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
        } else if arg == "--subdivisions" && index + 1 < args.count {
            value, valid, remainder := string_to_int(args[index + 1]);
            if !valid || remainder.count != 0 || value < 0 || value > ICOSPHERE_MAX_LEVEL {
                print(USAGE);
                exit(2);
            }
            options.subdivisions = value;
            index += 2;
        } else if arg == "--smooth" {
            options.smooth = true;
            index += 1;
        } else if arg == "--env" && index + 1 < args.count {
            if !cubemap_name_valid(args[index + 1]) {
                print(USAGE);
                exit(2);
            }
            options.environment = args[index + 1];
            index += 2;
        } else if arg == "--ambient" && index + 1 < args.count {
            if !parse_rgb(args[index + 1], *options.ambient) {
                print(USAGE);
                exit(2);
            }
            index += 2;
        } else if arg == "--diffuse" && index + 1 < args.count {
            if !parse_rgb(args[index + 1], *options.diffuse) {
                print(USAGE);
                exit(2);
            }
            index += 2;
        } else if arg == "--specular" && index + 1 < args.count {
            if !parse_rgb(args[index + 1], *options.specular) {
                print(USAGE);
                exit(2);
            }
            index += 2;
        } else if arg == "--shininess" && index + 1 < args.count {
            value, valid, remainder := string_to_float(args[index + 1]);
            if !valid || remainder.count != 0 || value < 1.0 || value > 128.0 {
                print(USAGE);
                exit(2);
            }
            options.shininess = value;
            index += 2;
        } else if arg == "--reflectivity" && index + 1 < args.count {
            value, valid, remainder := string_to_float(args[index + 1]);
            if !valid || remainder.count != 0 || value < 0.0 || value > 1.0 {
                print(USAGE);
                exit(2);
            }
            options.reflectivity = value;
            index += 2;
        } else {
            print(USAGE);
            exit(2);
        }
    }

    if !run_window(frame_limit, options) exit(1);
}

cubemap_name_valid :: (name: string) -> bool {
    for candidate: CUBEMAP_NAMES if candidate == name return true;
    return false;
}

parse_rgb :: (text: string, out: *Vector3) -> bool {
    parts: [..] string;
    defer array_free(parts);

    start: s64;
    for *text {
        if it.* != #char "," continue;
        array_add(*parts, String.slice(text, start, it_index - start));
        start = it_index + 1;
    }
    array_add(*parts, String.slice(text, start, text.count - start));

    if parts.count != 3 return false;

    values: [3] float;
    for part, index: parts {
        value, valid, remainder := string_to_float(part);
        if !valid || remainder.count != 0 return false;
        values[index] = value;
    }

    out.* = .{ values[0], values[1], values[2] };
    return true;
}

run_window :: (frame_limit: s32, options: Scene_Options) -> bool {
    app, opened := support.open_window("Cubemap Reflection");
    if !opened return false;
    defer support.close_window(*app);

    scene: Scene;
    defer deinit(*scene);
    if !init_root(*scene, app.instance, app.device) return false;
    if !attach_canvas(*scene, app.window, app.surface, app.adapter) return false;

    width, height, _ := tgpu.contextRefreshSize(*scene.canvas, *scene.root);
    aspect := 1.0;
    if width > 0 && height > 0 aspect = cast(float) width / cast(float) height;

    if !init_resources(*scene, options, tgpu.contextFormat(*scene.canvas), aspect) return false;

    input: Cubemap_Input;
    defer array_free(input.events);

    frames := 0;
    while frame_limit == 0 || frames < frame_limit {
        support.pointer_update_window_events(app.window, *input.native_drag, events = *input.events,
                                             ordered_wheel = true);
        quit := false;
        for events_this_frame {
            if it.type == .QUIT quit = true;
            if it.type == .KEYBOARD && it.key_pressed && !it.repeat {
                if it.key_code == .ESCAPE quit = true;
                if it.key_code == cast(Key_Code) #char "N" set_smooth(*scene, !scene.smooth);
                if it.key_code == cast(Key_Code) #char "]" set_subdivisions(*scene, scene.subdivisions + 1);
                if it.key_code == cast(Key_Code) #char "[" set_subdivisions(*scene, scene.subdivisions - 1);
                if it.key_code == cast(Key_Code) #char "1" request_environment(*scene, CUBEMAP_NAMES[0]);
                if it.key_code == cast(Key_Code) #char "2" request_environment(*scene, CUBEMAP_NAMES[1]);
                if it.key_code == cast(Key_Code) #char "3" request_environment(*scene, CUBEMAP_NAMES[2]);
                if it.key_code == cast(Key_Code) #char "4" request_environment(*scene, CUBEMAP_NAMES[3]);
            }
            if it.type == .WINDOW && it.window_event_type == .LOST_FOCUS
                support.pointer_drag_clear(*input.drag);
        }
        if quit break;

        for event: input.events cubemap_pointer_event(*input, *scene.camera, event,
                                                      cast(float) height);
        wgpuInstanceProcessEvents(app.instance);

        width, height, size_status := tgpu.contextRefreshSize(*scene.canvas, *scene.root);

        if size_status == .SUSPENDED {
            sleep_milliseconds(16);
            continue;
        }

        if size_status == .FAILED return false;

        if size_status == .REBUILD_REQUIRED {
            if !rebuild_for_format(*scene, tgpu.contextFormat(*scene.canvas)) return false;
            continue;
        }

        if !handle_resize(*scene, width, height) return false;

        advance_environment_load(*scene);

        scene.frame_width = width;
        scene.frame_height = height;
        outcome := tgpu.canvasDrawFrame(*scene.canvas, canvas_submit, *scene);
        wgpuInstanceProcessEvents(app.instance);

        if outcome == .FAILED return false;
        if outcome == .SKIPPED {
            sleep_milliseconds(1);
            continue;
        }

        frames += 1;
    }

    print("cubemap-reflection: % env, subdivisions % (effective %), % normals, drew % frames, % face uploads, % geometry misses, % dispatches, % camera writes, % material writes\n",
          scene.cubemap.name, scene.subdivisions, scene.effective_level,
          ifx scene.smooth then "smooth" else "flat", scene.frames, scene.face_uploads,
          scene.generator.cache_misses, scene.generator.dispatches, scene.camera_writes,
          scene.material_writes);
    return true;
}

canvas_submit :: (view: WGPUTextureView, userdata: *void) -> bool {
    scene := cast(*Scene) userdata;
    return render_frame(scene, view, scene.frame_width, scene.frame_height);
}
