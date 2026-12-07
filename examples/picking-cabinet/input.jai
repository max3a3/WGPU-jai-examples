// Cabinet input uses Example_Support's shared orbit camera and native pointer capture.
#import "Basic";
#import "Math";
#import "Input";
#import "Window_Creation";

CABINET_FIELD_OF_VIEW :: PI / 3;
CABINET_INITIAL_TARGET :: xyz(120, 80, 0);
CABINET_INITIAL_TILT :: -0.2 * PI;
CABINET_INITIAL_RADIUS :: 300;
CABINET_CLICK_SLOP :: 1.0;

cabinet_orbit_settings :: () -> support.Orbit_Settings {
    return .{ sensitivity = 0.01, fov = CABINET_FIELD_OF_VIEW, near = 1, far = 2000,
              min_radius = 0.01, max_radius = 2000 };
}

cabinet_orbit_camera :: (aspect: float) -> support.Orbit_Camera {
    eye := CABINET_INITIAL_TARGET + xyz(0, -sin(CABINET_INITIAL_TILT) * CABINET_INITIAL_RADIUS,
                                        cos(CABINET_INITIAL_TILT) * CABINET_INITIAL_RADIUS);
    return support.orbit_start(eye, CABINET_INITIAL_TARGET, aspect, cabinet_orbit_settings());
}

Cabinet_Input :: struct {
    drag: support.Pointer_Drag = .{ allowed_buttons = support.POINTER_LEFT | support.POINTER_MIDDLE };
    button: u32;
    pointer_id: u32;
    pointer_active: bool;
    pointer_x, pointer_y, press_x, press_y, max_move: float;
    can_pick: bool;
    events: [..] support.Pointer_Event;
}

Cabinet_Input_Result :: struct {
    quit: bool;
    camera_changed: bool;
    frame_requested: bool;
    clicked: bool;
    click_x, click_y: float;
}

cabinet_input_frame :: (input: *Cabinet_Input, window: Window_Type, camera: *support.Orbit_Camera,
                        now_seconds: float) -> result: Cabinet_Input_Result {
    support.pointer_update_window_events(window, *input.drag, null, *input.events,
                                         ordered_wheel = true);

    for event: input.events {
        if event.kind == .DOWN {
            input.button = event.button;
            input.pointer_id = event.pointer_id;
            input.pointer_active = true;
            input.pointer_x = event.x;
            input.pointer_y = event.y;
            input.press_x = event.x;
            input.press_y = event.y;
            input.max_move = 0;
            input.can_pick = event.source == .MOUSE && event.button == 0 && !event.shift;
            continue;
        }

        if event.kind == .MOVE {
            if input.pointer_active && input.pointer_id == event.pointer_id {
                offset_x := event.x - input.press_x;
                offset_y := event.y - input.press_y;
                distance := sqrt(offset_x * offset_x + offset_y * offset_y);
                input.max_move = max(input.max_move, distance);
                dx := event.x - input.pointer_x;
                dy := event.y - input.pointer_y;
                input.pointer_x = event.x;
                input.pointer_y = event.y;
                if dx != 0 || dy != 0 {
                    if input.button == 1 || event.shift {
                        support.camera_translate(camera, dx, dy);
                        result.camera_changed = true;
                    } else if input.button == 0 {
                        support.orbit_drag(camera, dx, dy);
                        result.camera_changed = true;
                    }
                }
            }
            continue;
        }

        if event.kind == .WHEEL {
            if event.wheel_delta != 0 {
                support.orbit_zoom(camera, event.wheel_delta * 0.25);
                result.camera_changed = true;
            }
            continue;
        }

        if event.kind == .UP {
            if input.can_pick && event.button == 0 && input.max_move <= CABINET_CLICK_SLOP &&
               event.x >= 0 && event.y >= 0 {
                result.clicked = true;
                result.click_x = event.x;
                result.click_y = event.y;
            }
            input.can_pick = false;
            input.pointer_active = false;
        }

        if event.kind == .CANCEL || event.kind == .LOST_CAPTURE {
            input.can_pick = false;
            input.pointer_active = false;
        }
    }

    for event: events_this_frame {
        if event.type == .QUIT result.quit = true;
        if event.type == .KEYBOARD && event.key_pressed {
            if event.key_code == .ESCAPE result.quit = true;
            if event.key_code == cast(Key_Code) #char "F" result.frame_requested = true;
        }
    }

    return result;
}

cabinet_pick_pixel :: (client_x, client_y, client_width, client_height: s64,
                       width, height: s64) -> x: u32, y: u32, ok: bool {
    if client_width <= 0 || client_height <= 0 || width <= 0 || height <= 0 return 0, 0, false;
    if client_x < 0 || client_y < 0 || client_x >= client_width || client_y >= client_height return 0, 0, false;

    pixel_x := client_x * width / client_width;
    pixel_y := client_y * height / client_height;
    if pixel_x >= width pixel_x = width - 1;
    if pixel_y >= height pixel_y = height - 1;
    return cast(u32) pixel_x, cast(u32) pixel_y, true;
}

cabinet_frame_selection :: (scene: Cabinet_Scene, camera: *support.Orbit_Camera) -> moved: bool {
    min_corner, max_corner, found := cabinet_selected_bounds(scene);
    if !found return false;

    extent := max_corner - min_corner;
    diameter := length(extent);
    horizontal_fov := 2.0 * atan(tan(camera.settings.fov * 0.5) * camera.aspect);
    fitting_fov := min(horizontal_fov, camera.settings.fov);
    distance := (diameter * 1.5 * 0.5) / tan(fitting_fov * 0.5);

    camera.radius = max(camera.settings.min_radius, distance);
    camera.target = min_corner + extent * 0.5;
    return true;
}

#scope_file
support :: #import "Example_Support";
