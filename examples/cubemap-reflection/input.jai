// Ordered native pointer events mapped to the shared orbit camera.
//
// Primary drag orbits, Shift + primary or middle drag pans, wheel dollies. The gesture belongs to
// the button that started it; the right button never captures, and focus/capture loss clears it.

Cubemap_Input :: struct {
    native_drag: pointer_support.Pointer_Drag = .{ allowed_buttons = 5 };
    drag: pointer_support.Pointer_Drag;
    button: u32;
    events: [..]pointer_support.Pointer_Event;
}

cubemap_pointer_event :: (input: *Cubemap_Input, camera: *pointer_support.Orbit_Camera,
                          event: pointer_support.Pointer_Event, height: float) {
    if event.kind == .WHEEL {
        if !input.drag.active || input.button == pointer_support.POINTER_LEFT {
            pointer_support.orbit_zoom(camera, clamp(event.wheel_delta, -60.0, 60.0) * 0.05);
        }
        return;
    }

    if event.kind == .DOWN && !input.drag.active {
        input.button = 0;
        if event.source == .TOUCH input.button = pointer_support.POINTER_LEFT;
        else if (event.buttons & pointer_support.POINTER_LEFT) != 0 input.button = pointer_support.POINTER_LEFT;
        else if (event.buttons & pointer_support.POINTER_MIDDLE) != 0 input.button = pointer_support.POINTER_MIDDLE;
    }

    if event.kind == .UP && input.button != 0 &&
       event.button != cubemap_button_index(input.button) return;

    dx, dy, moved := pointer_support.pointer_event_delta(*input.drag, event);
    if !input.drag.active input.button = 0;
    if !moved return;

    if input.button == pointer_support.POINTER_LEFT {
        if event.shift pointer_support.camera_translate(camera, dx, dy);
        else pointer_support.orbit_drag(camera, dx, dy);
    } else if input.button == pointer_support.POINTER_MIDDLE {
        pointer_support.camera_translate(camera, dx, dy);
    }
}

#scope_file
pointer_support :: #import "Example_Support";

cubemap_button_index :: (button: u32) -> u32 {
    if button == pointer_support.POINTER_MIDDLE return 1;
    return 0;
}
