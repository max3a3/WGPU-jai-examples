// Ordered native pointer events mapped to OGPU Orbit.
//
// Repo mapping: primary drag orbits, Shift + primary or middle drag pans, wheel dollies. A touch or
// pen contact rotates. The gesture belongs to the button that started it.

Skinning_Input :: struct {
    native_drag: pointer_support.Pointer_Drag = .{ allowed_buttons = 7 };
    drag: pointer_support.Pointer_Drag;
    // Button bit that owns the current gesture; 0 when no unowned press started one.
    button: u32;
    events: [..] pointer_support.Pointer_Event;
}

skinning_pointer_event :: (input: *Skinning_Input, orbit: *pointer_ogpu.Orbit,
                           event: pointer_support.Pointer_Event, height: float) {
    if event.kind == .WHEEL {
        if !input.drag.active || input.button == pointer_support.POINTER_LEFT
            pointer_ogpu.dolly_orbit(orbit, event.wheel_delta);
        return;
    }

    if event.kind == .DOWN && !input.drag.active {
        input.button = 0;
        if event.source == .TOUCH input.button = pointer_support.POINTER_LEFT;
        else if (event.buttons & pointer_support.POINTER_LEFT) != 0 input.button = pointer_support.POINTER_LEFT;
        else if (event.buttons & pointer_support.POINTER_MIDDLE) != 0 input.button = pointer_support.POINTER_MIDDLE;
    }

    // An unrelated button release must not end the gesture a primary or middle press started.
    if event.kind == .UP && input.button != 0 && event.button != skinning_button_index(input.button) return;

    dx, dy, moved := pointer_support.pointer_event_delta(*input.drag, event);
    if !input.drag.active input.button = 0;
    if !moved return;

    if input.button == pointer_support.POINTER_LEFT {
        if event.shift pointer_ogpu.pan_orbit(orbit, dx, dy, height);
        else pointer_ogpu.rotate_orbit(orbit, dx, dy, height);
    } else if input.button == pointer_support.POINTER_MIDDLE {
        pointer_ogpu.pan_orbit(orbit, dx, dy, height);
    }
}

#scope_file
pointer_support :: #import "Example_Support";
pointer_ogpu :: #import "OGPU";

skinning_button_index :: (button: u32) -> u32 {
    if button == pointer_support.POINTER_MIDDLE return 1;
    return 0;
}
