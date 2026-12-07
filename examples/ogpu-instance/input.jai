// Ordered native pointer events mapped to OGPU Orbit and the client's hover cursor.
//
// Repo mapping: primary drag orbits, Shift + primary or middle drag pans, wheel dollies. A touch or
// pen contact rotates. Focus/capture loss clears the drag so a stale drag cannot move the camera on
// return.

Instancing_Input :: struct {
    native_drag: pointer_support.Pointer_Drag = .{ allowed_buttons = 7 };
    drag: pointer_support.Pointer_Drag;
    // Button bit that owns the current gesture; 0 when no unowned press started one.
    button: u32;
    events: [..] pointer_support.Pointer_Event;
}

instancing_pointer_event :: (input: *Instancing_Input, orbit: *pointer_ogpu.Orbit,
                             client: *Instancing_Picking,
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

    if event.kind == .DOWN || event.kind == .MOVE
        handle_move(client, event.x, event.y);

    // An unrelated button release must not end the gesture a primary or middle press started.
    if event.kind == .UP && input.button != 0 && event.button != instancing_button_index(input.button) return;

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

instancing_button_index :: (button: u32) -> u32 {
    if button == pointer_support.POINTER_MIDDLE return 1;
    return 0;
}
