// Render Bundles: record the per-cube draw sequence once and replay it each frame.
//
// Port of ts-reference/render-bundles/index.ts. The scene is a grid of cubes displaced into terrain
// by a hashed value-noise field, one draw per cube with firstInstance selecting its storage model.
// `--direct` records the same loop into the pass every frame for the A/B comparison.
//
// The scene (matching the upstream procedures) lives in `scene.jai` so the smoke can reuse it; this
// file keeps the native entry point and the frame loop.

#import "Basic";
#import "Input";
#import "Extensions/WebGPU";
#load "scene.jai";

main :: () {
    args := get_command_line_arguments();
    defer free(args.data);

    frame_limit: s32;
    cube_count := DEFAULT_CUBE_COUNT;
    direct := false;
    index := 1;

    while index < args.count {
        arg := args[index];

        if arg == "--frames" && index + 1 < args.count {
            count, valid, remainder := string_to_int(args[index + 1]);
            if !valid || remainder.count != 0 || count < 0 || count > 0x7fff_ffff {
                print("usage: render_bundle [--frames N] [--cubes N] [--direct]\n");
                exit(2);
            }
            frame_limit = cast(s32) count;
            index += 2;
        } else if arg == "--cubes" && index + 1 < args.count {
            count, valid, remainder := string_to_int(args[index + 1]);
            if !valid || remainder.count != 0 || !cube_count_allowed(count) {
                print("usage: render_bundle [--frames N] [--cubes N] [--direct]\n");
                exit(2);
            }
            cube_count = count;
            index += 2;
        } else if arg == "--direct" {
            direct = true;
            index += 1;
        } else {
            print("usage: render_bundle [--frames N] [--cubes N] [--direct]\n");
            exit(2);
        }
    }

    if !run_window(frame_limit, cube_count, direct) exit(1);
}

run_window :: (frame_limit: s32, cube_count: s64, direct: bool) -> bool {
    app, opened := support.open_window("Render Bundles");
    if !opened return false;
    defer support.close_window(*app);

    scene: Scene;
    defer deinit_scene(*scene);
    if !init_scene(*scene, app.device) return false;

    canvas, canvas_ok := tgpu.configureContext(*scene.root, .{
        window = app.window,
        surface = app.surface,
        adapter = app.adapter,
        alpha_mode = .Premultiplied,
    });
    if !canvas_ok return false;
    scene.canvas = canvas;
    scene.has_canvas = true;

    if !init_resources(*scene, cube_count, direct, tgpu.contextFormat(*canvas)) return false;

    input: Render_Bundle_Input;
    defer array_free(input.events);

    frames := 0;
    while frame_limit == 0 || frames < frame_limit {
        support.pointer_update_window_events(app.window, *input.native_drag, events = *input.events,
                                             ordered_wheel = true);
        quit := false;
        for events_this_frame {
            if it.type == .QUIT quit = true;
            if it.type == .KEYBOARD && it.key_pressed && it.key_code == .ESCAPE quit = true;
        }
        if quit break;

        // Consume the batch even when the drawable skips, so a release or capture loss is not lost.
        for event: input.events render_bundle_pointer_event(*input, *scene.camera, event);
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

    record_ms, submit_ms: float;
    if scene.timed_frames > 0 {
        record_ms = cast(float) scene.record_ns / 1_000_000.0 / cast(float) scene.timed_frames;
        submit_ms = cast(float) scene.submit_ns / 1_000_000.0 / cast(float) scene.timed_frames;
    }

    draw_commands := scene.last_record_draws;
    if !scene.direct draw_commands = scene.bundle.draw_count;

    print("render-bundle: % cubes, % mode, drew % frames, % bundle builds, build % ms, record % ms, submit % ms, % draw commands, % execute calls
",
          scene.cube_count, ifx scene.direct then "direct" else "bundle", frames,
          scene.bundle_builds, scene.bundle_build_ms, record_ms, submit_ms, draw_commands,
          scene.execute_calls);
    return true;
}

