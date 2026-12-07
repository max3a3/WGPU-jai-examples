// Adapts shared pointer deltas to the example camera.
#import "Basic";
#import "Input";
#import "Window_Creation";

Point_Light_Pointer_Source :: point_light_input_support.Pointer_Source;

Point_Light_Pointer_Kind :: point_light_input_support.Pointer_Kind;

Point_Light_Pointer_Event :: point_light_input_support.Pointer_Event;

Point_Light_Drag :: point_light_input_support.Pointer_Drag;

point_light_drag_clear :: (drag: *Point_Light_Drag) {
    point_light_input_support.pointer_drag_clear(drag);
}

// Returns the orbit delta for one ordered pointer event.
point_light_pointer_event :: (drag: *Point_Light_Drag, event: Point_Light_Pointer_Event) -> dx: float, dy: float, moved: bool {
    return point_light_input_support.pointer_event_delta(drag, event);
}

point_light_apply_pointer_event :: (camera: *Point_Light_Camera, drag: *Point_Light_Drag,
                                    event: Point_Light_Pointer_Event) -> changed: bool {
    dx, dy, moved := point_light_pointer_event(drag, event);

    if moved {
        if (event.buttons & point_light_input_support.POINTER_MIDDLE) != 0 ||
           (event.source == .MOUSE && (event.buttons & point_light_input_support.POINTER_LEFT) != 0 && event.shift) {
            point_light_input_support.camera_translate(camera, dx, dy);
            changed = true;
        } else if event.source != .MOUSE || (event.buttons & point_light_input_support.POINTER_LEFT) != 0 {
            point_light_input_support.orbit_drag(camera, dx, dy);
            changed = true;
        }
    }

    return changed;
}

// Pumps one frame of ordered pointer events and applies their deltas to the camera.
update_point_light_window_events :: (window: Window_Type, camera: *Point_Light_Camera,
                                     native_drag, camera_drag: *Point_Light_Drag,
                               events: *[..] Point_Light_Pointer_Event) -> changed: bool {
    point_light_input_support.pointer_update_window_events(window, native_drag, events = events);
    for event: events.* if point_light_apply_pointer_event(camera, camera_drag, event) changed = true;

    return changed;
}

#scope_file
point_light_input_support :: #import "Example_Support";
