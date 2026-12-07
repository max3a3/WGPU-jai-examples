// Adapts shared pointer deltas to the example camera.
#import "Basic";
#import "Input";
#import "Window_Creation";

Phong_Pointer_Source :: phong_input_support.Pointer_Source;

Phong_Pointer_Kind :: phong_input_support.Pointer_Kind;

Phong_Pointer_Event :: phong_input_support.Pointer_Event;

Phong_Drag :: phong_input_support.Pointer_Drag;

phong_drag_clear :: (drag: *Phong_Drag) {
    phong_input_support.pointer_drag_clear(drag);
}

// Returns the orbit delta for one ordered pointer event.
phong_pointer_event :: (drag: *Phong_Drag, event: Phong_Pointer_Event) -> dx: float, dy: float, moved: bool {
    return phong_input_support.pointer_event_delta(drag, event);
}

phong_apply_pointer_event :: (camera: *Phong_Camera, drag: *Phong_Drag,
                              event: Phong_Pointer_Event) -> changed: bool {
    dx, dy, moved := phong_pointer_event(drag, event);

    if moved {
        if (event.buttons & phong_input_support.POINTER_MIDDLE) != 0 ||
           (event.source == .MOUSE && (event.buttons & phong_input_support.POINTER_LEFT) != 0 && event.shift) {
            phong_input_support.camera_translate(camera, dx, dy);
            changed = true;
        } else if event.source != .MOUSE || (event.buttons & phong_input_support.POINTER_LEFT) != 0 {
            phong_input_support.orbit_drag(camera, dx, dy);
            changed = true;
        }
    }

    return changed;
}

// Pumps one frame of ordered pointer events and applies their deltas to the camera.
update_phong_window_events :: (window: Window_Type, camera: *Phong_Camera,
                               native_drag, camera_drag: *Phong_Drag,
                               events: *[..] Phong_Pointer_Event) -> changed: bool {
    phong_input_support.pointer_update_window_events(window, native_drag, events = events);
    for event: events.* if phong_apply_pointer_event(camera, camera_drag, event) changed = true;

    return changed;
}

#scope_file
phong_input_support :: #import "Example_Support";
