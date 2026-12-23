// MicroUI state, widgets and the ordered input adapter for ui-example.
// Text rendering, atlas and command conversion live in the shared
// Microui_WGPU module (mui); this file keeps the Color window layout, the
// selected color and the press/move/release semantics.
#import "Basic";
#import "Extensions/WebGPU";
#if OS != .WASM { Mu :: #import "Microui-Jai"; }
mui :: #import "Microui_WGPU";

UI_FONT_PIXEL_SIZE :: 14;

Ui_Choice :: enum {
    Red;
    Green;
};

RED_COLOR :: mui.RGBA.{ 255, 0, 0, 255 };
GREEN_COLOR :: mui.RGBA.{ 0, 255, 0, 255 };

Ui_State :: struct {
    using panel: mui.Panel;
    choice: Ui_Choice;
    color: mui.RGBA;
    #if OS != .WASM {
        slider_rects: [4] Mu.Rect;
        swatch_rect: Mu.Rect;
        red_rect: Mu.Rect;
        green_rect: Mu.Rect;
        window_rect: Mu.Rect;
        rects_valid: bool;
    }
}

ui_new :: (ui: *Ui_State, root: *tgpu.Root, format: WGPUTextureFormat) -> bool {
    if !mui.init(*ui.panel, root, format, UI_FONT_PIXEL_SIZE) return false;
    #if OS != .WASM {
        ui.ctx.draw_frame = (rect: Mu.Rect, colorid: Mu.Color_Type) {
            Mu.draw_rect(rect, context.mu_ctx.style.colors[colorid]);
        };
    }
    ui_select(ui, .Red);
    return true;
}

ui_release :: (ui: *Ui_State) {
    mui.release(*ui.panel);
    ui.* = .{};
}

// Selecting a preset replaces any fine-tuned color: the sliders then show
// the preset, and dragging them edits `color` away from it.
ui_select :: (ui: *Ui_State, choice: Ui_Choice) {
    ui.choice = choice;
    ui.color = RED_COLOR;
    if choice == .Green ui.color = GREEN_COLOR;
}

ui_reopen :: (ui: *Ui_State) { mui.reopen(*ui.panel, "Color"); }

ui_evaluate :: (ui: *Ui_State) {
    panel := *ui.panel;
    line: s32;
    #if OS != .WASM {
        ui.rects_valid = false;
        line = mui.line_height(ui.renderer);
        panel.bounds = .{12, 12, 264, line * 3 + 84 + ui.style.title_height};
    }
    while mui.begin(panel, "Color") {
        mui.row(panel, 1, line + 8);
        mui.label(panel, "Color");
        mui.row(panel, 2, line + 20);
        #if OS != .WASM {
            ui.window_rect = Mu.get_current_container().rect;
            ui_set_button_colors(ui, .{200,30,30,255}, .{230,60,60,255}, .{150,20,20,255});
        }
        if mui.button(panel, "Red") ui_select(ui, .Red);
        #if OS != .WASM {
            ui.red_rect = ui.ctx.last_rect;
            ui_set_button_colors(ui, .{30,170,30,255}, .{60,200,60,255}, .{20,120,20,255});
        }
        if mui.button(panel, "Green") ui_select(ui, .Green);
        #if OS != .WASM {
            ui.green_rect = ui.ctx.last_rect;
            ui.rects_valid = true;
        }
        mui.rgba(panel, "RGBA:", *ui.color);
        #if OS != .WASM {
            ui.slider_rects = panel.last_color.channel_rects;
            ui.swatch_rect = panel.last_color.swatch_rect;
        }
        mui.end(panel);
        if !mui.pending(panel) break;
    }
}

#if OS != .WASM {
ui_set_button_colors :: (ui: *Ui_State, base, hover, pressed: Mu.Color) {
    ui.style.colors[Mu.Color_Type.BUTTON] = base;
    ui.style.colors[Mu.Color_Type.BUTTONHOVER] = hover;
    ui.style.colors[Mu.Color_Type.BUTTONFOCUS] = pressed;
}

// Evaluates only to drive input state (hover root, focus, submit). The
// command list and its copied label strings are throwaway, so the
// evaluation gets its own scratch mark, rewound on exit.
ui_evaluate_scratch :: (ui: *Ui_State) {
    mark := get_temporary_storage_mark();
    defer set_temporary_storage_mark(mark);
    ui_evaluate(ui);
}

// Applies one ordered pointer batch. On primary down the window is first evaluated
// at the press location to establish the MicroUI hover root, then the mousedown is
// delivered and the UI evaluated again so the pressed button can focus and submit
// even for a down/up pair inside a single batch (Mu.end clears mouse_pressed, so
// the establishing evaluation must precede the mousedown). The render evaluation
// picks up the latest move. Primary up applies the endpoint while the control is
// still held, which also handles move and up arriving between renders.
ui_apply_events :: (ui: *Ui_State, events: [] support.Pointer_Event) {
    prior := context.mu_ctx;
    context.mu_ctx = ui.ctx;
    defer context.mu_ctx = prior;

    for event: events {
        x := cast(s32) event.x;
        y := cast(s32) event.y;

        if event.kind == .DOWN {
            if event.button != 0 continue;
            Mu.input_mousemove(x, y);
            ui_evaluate_scratch(ui);
            Mu.input_mousedown(x, y, .LEFT);
            ui_evaluate_scratch(ui);
        } else if event.kind == .MOVE {
            Mu.input_mousemove(x, y);
        } else if event.kind == .UP {
            if event.button != 0 continue;
            if cast(bool) (context.mu_ctx.mouse_down & Mu.Mouse.LEFT) {
                Mu.input_mousemove(x, y);
                ui_evaluate_scratch(ui);
            }
            Mu.input_mouseup(x, y, .LEFT);
            ui_evaluate_scratch(ui);
        } else if event.kind == .CANCEL || event.kind == .LOST_CAPTURE {
            Mu.input_mouseup(x, y, .LEFT);
            ui_evaluate_scratch(ui);
        }
    }
}
}
