// Local pointer, stroke and zoom state for the Game of Life example.
#import "Basic";

gl_Pointer_Source :: gl_support.Pointer_Source;
gl_Pointer_Kind :: gl_support.Pointer_Kind;
gl_Pointer_Event :: gl_support.Pointer_Event;

gl_MIN_ZOOM :: 1.0;
gl_MAX_ZOOM :: 32.0;
gl_ZOOM_STEP :: 0.3;
gl_POINTER_LEFT :: gl_support.POINTER_LEFT;
gl_POINTER_RIGHT :: gl_support.POINTER_RIGHT;

gl_Point :: struct {
    x, y: float;
};

gl_Touch_Mode :: enum { NONE; DRAW; PAN };

gl_Stroke_State :: struct {
    has_endpoint := false;
    endpoint: gl_Point;
    has_last := false;
    last: gl_Point;
};

gl_Input_State :: struct {
    zoom_level: float = gl_MIN_ZOOM;
    zoom_center: gl_Point = .{ x = 0.5, y = 0.5 };
    zoom_locked := false;

    pointer_active := false;
    pointer_source: gl_Pointer_Source;
    pointer_id: u32;
    pointer_drawing := false;
    touch_mode: gl_Touch_Mode = .NONE;
    last_touch_screen: gl_Point;

    stroke: gl_Stroke_State;
};

gl_input_init :: (input: *gl_Input_State) {
    input.* = gl_Input_State.{
        zoom_level = gl_MIN_ZOOM,
        zoom_center = .{ x = 0.5, y = 0.5 },
    };
}

// Maps client coordinates through the framebuffer's DPI ratios into the centered square.
// Invalid or minimized dimensions do not produce a usable screen point.
gl_client_to_screen :: (client_x, client_y: float, client_width, client_height: s32,
                        framebuffer_width, framebuffer_height: s32) -> screen: gl_Point, ok: bool {
    if client_width <= 0 || client_height <= 0 || framebuffer_width <= 0 || framebuffer_height <= 0 return;

    fb_width := cast(float) framebuffer_width;
    fb_height := cast(float) framebuffer_height;
    scale_x := fb_width / cast(float) client_width;
    scale_y := fb_height / cast(float) client_height;
    square_size := min(fb_width, fb_height);
    square_left := (fb_width - square_size) * 0.5;
    square_top := (fb_height - square_size) * 0.5;
    framebuffer_x := client_x * scale_x;
    framebuffer_y := client_y * scale_y;

    screen.x = gl_clamp01((framebuffer_x - square_left) / square_size);
    screen.y = gl_clamp01((framebuffer_y - square_top) / square_size);
    ok = true;
    return;
}

gl_screen_to_uv :: (input: *gl_Input_State, screen: gl_Point) -> gl_Point {
    return .{
        x = (screen.x - 0.5) / input.zoom_level + input.zoom_center.x,
        y = (screen.y - 0.5) / input.zoom_level + input.zoom_center.y,
    };
}

gl_clamp_zoom_center :: (input: *gl_Input_State) {
    half_view := 0.5 / input.zoom_level;
    input.zoom_center.x = min(1 - half_view, max(half_view, input.zoom_center.x));
    input.zoom_center.y = min(1 - half_view, max(half_view, input.zoom_center.y));
}

gl_apply_zoom :: (input: *gl_Input_State, delta: float) -> changed: bool {
    old_level := input.zoom_level;
    old_center := input.zoom_center;
    old_locked := input.zoom_locked;

    input.zoom_level = min(gl_MAX_ZOOM, max(gl_MIN_ZOOM, input.zoom_level + delta));
    if input.zoom_level <= gl_MIN_ZOOM {
        input.zoom_level = gl_MIN_ZOOM;
        input.zoom_locked = false;
    }
    gl_clamp_zoom_center(input);

    return input.zoom_level != old_level || input.zoom_center.x != old_center.x ||
           input.zoom_center.y != old_center.y || input.zoom_locked != old_locked;
}

// Positive wheel delta zooms out by one 0.3 step; negative delta zooms in.
gl_wheel :: (input: *gl_Input_State, delta_y: float) -> bool {
    delta := ifx delta_y > 0 then -gl_ZOOM_STEP else gl_ZOOM_STEP;
    return gl_apply_zoom(input, delta);
}

gl_pointer_follow :: (input: *gl_Input_State, screen: gl_Point) -> changed: bool {
    if input.zoom_locked || input.zoom_level <= gl_MIN_ZOOM return false;

    input.zoom_center = screen;
    gl_clamp_zoom_center(input);
    return true;
}

gl_stroke_clear :: (input: *gl_Input_State) {
    input.stroke = gl_Stroke_State.{};
}

gl_stroke_begin :: (input: *gl_Input_State, uv: gl_Point) {
    gl_stroke_clear(input);
    input.stroke.has_endpoint = true;
    input.stroke.endpoint = uv;
}

gl_stroke_move :: (input: *gl_Input_State, uv: gl_Point) -> changed: bool {
    if !input.stroke.has_endpoint return false;
    if input.stroke.endpoint.x == uv.x && input.stroke.endpoint.y == uv.y return false;

    input.stroke.endpoint = uv;
    return true;
}

// Returns this frame's segment and advances its previous endpoint. With no new endpoint, the
// previous endpoint is cleared so a later press cannot start from a stale position.
gl_stroke_segment :: (input: *gl_Input_State) -> has_stroke: bool, start: gl_Point, end: gl_Point {
    if !input.stroke.has_endpoint {
        input.stroke.has_last = false;
        return;
    }

    has_stroke = true;
    end = input.stroke.endpoint;
    start = ifx input.stroke.has_last then input.stroke.last else end;
    input.stroke.last = end;
    input.stroke.has_last = true;
    return;
}

gl_pointer_stop :: (input: *gl_Input_State) {
    input.pointer_active = false;
    input.pointer_drawing = false;
    input.pointer_id = 0;
    input.touch_mode = .NONE;
    input.last_touch_screen = .{ x = 0, y = 0 };
    gl_stroke_clear(input);
}

// shortcut: Example_Support tracks one active pointer; add ordered multi-pointer events for pinch and midpoint paint.
// Touch draws with one finger at 1x and pans with one finger while zoomed.
gl_apply_pointer_event :: (input: *gl_Input_State, event: gl_Pointer_Event,
                           screen: gl_Point) -> changed: bool {
    if event.kind == .DOWN {
        if event.source == .MOUSE && (event.buttons & gl_POINTER_RIGHT) != 0 {
            input.zoom_locked = !input.zoom_locked;
            return true;
        }

        if input.pointer_active return false;
        if event.source == .MOUSE && (event.buttons & gl_POINTER_LEFT) == 0 return false;

        input.pointer_active = true;
        input.pointer_source = event.source;
        input.pointer_id = event.pointer_id;

        if event.source == .TOUCH {
            if input.zoom_level > gl_MIN_ZOOM {
                input.touch_mode = .PAN;
                input.last_touch_screen = screen;
            } else {
                input.touch_mode = .DRAW;
                input.pointer_drawing = true;
                gl_stroke_begin(input, gl_screen_to_uv(input, screen));
            }
        } else {
            input.pointer_drawing = true;
            gl_stroke_begin(input, gl_screen_to_uv(input, screen));
        }

        return true;
    }

    if event.kind == .MOVE {
        if event.source == .TOUCH {
            if !input.pointer_active || input.pointer_source != event.source ||
               input.pointer_id != event.pointer_id return false;

            if input.touch_mode == .PAN {
                input.zoom_center.x -= (screen.x - input.last_touch_screen.x) / input.zoom_level;
                input.zoom_center.y -= (screen.y - input.last_touch_screen.y) / input.zoom_level;
                input.last_touch_screen = screen;
                gl_clamp_zoom_center(input);
                return true;
            }

            if input.touch_mode != .DRAW return false;
            return gl_stroke_move(input, gl_screen_to_uv(input, screen));
        }

        if input.pointer_active &&
           (input.pointer_source != event.source || input.pointer_id != event.pointer_id) return false;

        changed = gl_pointer_follow(input, screen);
        if input.pointer_active && input.pointer_drawing {
            changed = gl_stroke_move(input, gl_screen_to_uv(input, screen)) || changed;
        }
        return changed;
    }

    if !input.pointer_active || input.pointer_source != event.source ||
       input.pointer_id != event.pointer_id return false;

    if event.source == .MOUSE && event.kind == .UP &&
       (event.buttons & gl_POINTER_LEFT) != 0 return false;

    gl_pointer_stop(input);
    return true;
}

#scope_file

gl_clamp01 :: (value: float) -> float {
    return min(1.0, max(0.0, value));
}

gl_support :: #import "Example_Support";
