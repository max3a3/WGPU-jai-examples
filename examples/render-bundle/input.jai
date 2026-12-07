// Ordered pointer events mapped to the shared orbit camera.
//
// Primary drag orbits, Shift + primary or middle drag pans, wheel dollies. The gesture belongs to
// the button that started it; focus/capture loss clears it.

Render_Bundle_Input :: struct {
    // The right button has no action here, so it never starts or captures a drag.
    native_drag: pointer_support.Pointer_Drag = .{ allowed_buttons = 5 };
    drag: pointer_support.Pointer_Drag;
    // Button bit that owns the current gesture; 0 when no unowned press started one.
    button: u32;
    events: [..] pointer_support.Pointer_Event;
}

render_bundle_pointer_event :: (input: *Render_Bundle_Input, camera: *pointer_support.Orbit_Camera,
                                event: pointer_support.Pointer_Event) {
    if event.kind == .WHEEL {
        if !input.drag.active || input.button == pointer_support.POINTER_LEFT {
            pointer_support.orbit_zoom(camera, -clamp(event.wheel_delta, -60.0, 60.0) * 0.05);
        }
        return;
    }

    if event.kind == .DOWN && !input.drag.active {
        input.button = 0;
        if event.source == .TOUCH input.button = pointer_support.POINTER_LEFT;
        else if (event.buttons & pointer_support.POINTER_LEFT) != 0 input.button = pointer_support.POINTER_LEFT;
        else if (event.buttons & pointer_support.POINTER_MIDDLE) != 0 input.button = pointer_support.POINTER_MIDDLE;
    }

    // An unrelated button release must not end the gesture a primary or middle press started.
    if event.kind == .UP && input.button != 0 && event.button != render_bundle_button_index(input.button) return;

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

render_bundle_button_index :: (button: u32) -> u32 {
    if button == pointer_support.POINTER_MIDDLE return 1;
    return 0;
}
