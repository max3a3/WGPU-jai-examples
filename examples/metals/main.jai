// Windowed scratched-steel sphere. Build natively with:
//   jaic -import_dir modules examples/metals/main.jai -exe .build/metals.exe
// The browser build uses the same entry point through Jacket's web target:
//   jacket build --target web
//
// The Steel material pane (top-right) edits both colors and the five material
// parameters with the pointer; Up/Down select a control, Left/Right adjust
// it, and Escape quits. Both paths route through Metals_Controls.
#import "Basic";
support :: #import "Example_Support";
#import "Input";
#import "Window_Creation";
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";
#load "metals.jai";
#load "gui.jai";

main :: () {
    #if OS == .WASM {
        if !run_browser() exit(1);
    } else {
        args := get_command_line_arguments();
        frame_limit: s32;
        trace := false;
        index := 1;

        while index < args.count {
            arg := args[index];
            if arg == "--frames" && index + 1 < args.count {
                frame_limit = cast(s32) string_to_int(args[index + 1]);
                index += 2;
            } else if tgpu.LEDGER_DEBUG && arg == "--trace" {
                trace = true;
                index += 1;
            } else {
                #if tgpu.LEDGER_DEBUG {
                    print("usage: metals [--frames N] [--trace]\n");
                } else {
                    print("usage: metals [--frames N]\n");
                }
                exit(2);
            }
        }

        if !run_window(frame_limit, trace) exit(1);
    }
}

Metals_Runtime :: struct {
    scene: Metals_Scene;
    gui: Metals_Gui;
    depth: Metals_Depth;
    clock: support.Frame_Clock;
    drag: support.Pointer_Drag;
    pointer_events: [..] support.Pointer_Event;
    frames: s64;
    elapsed_seconds: float;
}

Metals_Frame_Result :: enum {
    DRAWN;
    SUSPENDED;
    SKIPPED;
    REBUILD;
    QUIT;
    FAILED;
}

metals_runtime_init :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                        canvas: *tgpu.Canvas_Context, runtime: *Metals_Runtime) -> bool {
    format := tgpu.contextFormat(canvas);
    controls := default_metals_controls();
    metals_load_settings(*controls);
    scene, scene_ok := create_metals_scene_checked(instance, device, root, format, controls);
    if !scene_ok return false;
    runtime.scene = scene;

    #if OS != .WASM {
        runtime.scene.stats.validation_scopes += 1;
        wgpuDevicePushErrorScope(device, .Validation);
    }
    gui_ok := metals_gui_new(*runtime.gui, root, format, *runtime.scene.controls);
    #if OS != .WASM {
        gui_error, gui_message := webgpu_pop_error_scope(instance, device);
        if gui_error != .NoError {
            log_error("metals: WebGPU % while creating the material pane: %", gui_error, gui_message);
            return false;
        }
    }
    if !gui_ok return false;

    initial_width := tgpu.contextWidth(canvas);
    initial_height := tgpu.contextHeight(canvas);
    if initial_width > 0 && initial_height > 0 {
        runtime.scene.stats.validation_scopes += 1;
        wgpuDevicePushErrorScope(device, .Validation);
        depth_ok := recreate_metals_depth(root, *runtime.depth, initial_width, initial_height);
        depth_error, depth_message := webgpu_pop_error_scope(instance, device);
        if !depth_ok || depth_error != .NoError {
            log_error("metals: initial depth setup failed: % %", depth_error, depth_message);
            return false;
        }
    }

    runtime.drag = .{ allowed_buttons = support.POINTER_LEFT };

    print("metals: % x %, surface format %, present mode %, alpha mode %\n",
          tgpu.contextWidth(canvas), tgpu.contextHeight(canvas), tgpu.contextFormat(canvas),
          tgpu.contextPresentMode(canvas), tgpu.contextAlphaMode(canvas));
    print("metals controls: pane sliders or Up/Down select, Left/Right adjust, Escape quit; selected %\n",
          metals_control_name(runtime.scene.controls.selected));

    return true;
}

metals_runtime_shutdown :: (runtime: *Metals_Runtime) {
    array_free(runtime.pointer_events);
    release_metals_depth(*runtime.depth);
    metals_gui_release(*runtime.gui);
    release_metals_scene(*runtime.scene);
}

// Advances one frame: input, resize and surface recovery, depth setup, clock,
// pane evaluation and combined scene/overlay draw. Callers decide how to wait
// or present when no frame was drawn.
metals_step_frame :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                      canvas: *tgpu.Canvas_Context, runtime: *Metals_Runtime,
                      window: Window_Type) -> Metals_Frame_Result {
    #if OS == .WASM {
        support.poll_events();
    } else {
        support.pointer_update_window_events(window, *runtime.drag, events = *runtime.pointer_events,
                                             ordered_wheel = true);
    }
    quit := false;
    lost_focus := false;

    for events_this_frame {
        if it.type == .QUIT quit = true;
        if it.type == .WINDOW && it.window_event_type == .LOST_FOCUS lost_focus = true;
        if it.type != .KEYBOARD || !it.key_pressed || it.repeat continue;

        if it.key_code == .ESCAPE quit = true;
        #if OS == .WASM {
            if it.key_code == cast(support.Input.Key_Code) #char "W"
                mui.reopen(*runtime.gui.panel, METALS_GUI_PANE_NAME);
        }
        if it.key_code == .ARROW_UP metals_cycle_control(*runtime.scene.controls, -1);
        if it.key_code == .ARROW_DOWN metals_cycle_control(*runtime.scene.controls, 1);
        if it.key_code == .ARROW_LEFT metals_adjust_selected(*runtime.scene.controls, -1);
        if it.key_code == .ARROW_RIGHT metals_adjust_selected(*runtime.scene.controls, 1);
    }
    if quit return .QUIT;

    #if OS != .WASM {
        if lost_focus metals_gui_clear_gesture(*runtime.gui, *runtime.scene.controls);
        metals_gui_apply_events(*runtime.gui, *runtime.scene.controls, runtime.pointer_events);
    }

    width, height, size_status := tgpu.contextRefreshSize(canvas, root);
    if size_status == .SUSPENDED {
        #if OS != .WASM metals_gui_clear_gesture(*runtime.gui, *runtime.scene.controls);
        wgpuInstanceProcessEvents(instance);
        return .SUSPENDED;
    }
    if size_status == .FAILED return .FAILED;

    if size_status == .REBUILD_REQUIRED {
        if !metals_gui_rebuild_checked(instance, device, root, *runtime.scene, *runtime.gui,
                                       tgpu.contextFormat(canvas)) return .FAILED;
        tgpu.contextRebuildComplete(canvas);
        return .REBUILD;
    }

    if !runtime.depth.texture.root || runtime.depth.width != width || runtime.depth.height != height {
        runtime.scene.stats.validation_scopes += 1;
        wgpuDevicePushErrorScope(device, .Validation);
        depth_ok := recreate_metals_depth(root, *runtime.depth, width, height);
        depth_error, depth_message := webgpu_pop_error_scope(instance, device);
        if !depth_ok || depth_error != .NoError {
            log_error("metals: depth resize failed: % %", depth_error, depth_message);
            return .FAILED;
        }
    }

    runtime.elapsed_seconds, _ = support.clock_tick(*runtime.clock);

    // The pane evaluates inside the frame before the Steel write, so a drag or
    // arrow edit lands in this frame's uniform. Uncaptured validation errors are
    // reported by the device callback installed at the ownership boundary;
    // interactive frames do not pay for a scope completion.
    outcome := metals_render_frame(*runtime.scene, *runtime.depth, *runtime.gui, width, height,
                                   runtime.elapsed_seconds, canvas = canvas);
    wgpuInstanceProcessEvents(instance);
    if outcome == .Failed return .FAILED;
    if outcome == .Skipped return .SKIPPED;

    record_metals_draw(*runtime.scene, true);
    runtime.frames += 1;
    return .DRAWN;
}

metals_print_summary :: (runtime: *Metals_Runtime) {
    print("metals: drew % frames at % seconds\n", runtime.frames, runtime.elapsed_seconds);
    print("metals stats: shader files %/parse %, scene writes %/bytes %, steel writes %/bytes %, scopes %, draws %/submits %/presents %, overlay passes %\n",
          runtime.scene.stats.shader_files_loaded, runtime.scene.stats.shader_parses,
          runtime.scene.stats.scene_writes, runtime.scene.stats.scene_write_bytes,
          runtime.scene.stats.steel_writes, runtime.scene.stats.steel_write_bytes,
          runtime.scene.stats.validation_scopes, runtime.scene.stats.draw_calls,
          runtime.scene.stats.submissions, runtime.scene.stats.presents, runtime.gui.overlay_passes);
}

#if OS != .WASM {
run_window :: (frame_limit: s32, trace := false) -> bool {
    app, opened := support.open_window("TypeGPU metals");
    if !opened return false;
    defer support.close_window(*app);

    root, root_ok := tgpu.initFromDevice(app.device);
    if !root_ok return false;
    #if tgpu.LEDGER_DEBUG {
        defer array_free(root.trace);
        if trace tgpu.rootEnableTrace(*root);
    }
    defer tgpu.destroy(*root);

    canvas, canvas_ok := tgpu.configureContext(*root, .{
        window = app.window,
        surface = app.surface,
        adapter = app.adapter,
        alpha_mode = .Premultiplied,
    });
    if !canvas_ok return false;
    defer tgpu.release(*canvas);

    runtime: Metals_Runtime;
    defer metals_runtime_shutdown(*runtime);
    if !metals_runtime_init(app.instance, app.device, *root, *canvas, *runtime) return false;

    while frame_limit == 0 || runtime.frames < frame_limit {
        result := metals_step_frame(app.instance, app.device, *root, *canvas, *runtime, app.window);
        if result == .QUIT break;
        if result == .FAILED return false;
        if result == .SUSPENDED { sleep_milliseconds(16); continue; }
        if result == .SKIPPED { sleep_milliseconds(1); continue; }
        if result == .REBUILD continue;
    }

    metals_print_summary(*runtime);
    #if tgpu.LEDGER_DEBUG {
        if trace {
            metals_gui_release(*runtime.gui);
            tgpu.destroy(*root);
            kinds := tgpu.rootTrace(*root);
            print("metals trace: % records\n", kinds.count);
            for kind: kinds print("  %\n", kind);
        }
    }
    return true;
}
}

#if OS == .WASM {
#load "../browser_panel.jai";
run_browser_scene :: (instance: WGPUInstance, device: WGPUDevice, surface: WGPUSurface,
                      root: *tgpu.Root, canvas: *tgpu.Canvas_Context) -> bool {
    runtime: Metals_Runtime;
    defer metals_runtime_shutdown(*runtime);
    if !metals_runtime_init(instance, device, root, canvas, *runtime) return false;

    no_window: Window_Type;

    while true {
        result := metals_step_frame(instance, device, root, canvas, *runtime, no_window);
        if result == .QUIT break;
        if result == .FAILED return false;

        if result == .SUSPENDED || result == .SKIPPED || result == .REBUILD {
            webgpu_present(surface);
            continue;
        }
    }

    metals_print_summary(*runtime);
    return true;
}
}
