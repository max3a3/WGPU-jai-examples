// Ordered native pointer events mapped to the shared OGPU Orbit.
//
// Primary drag rotates, Shift + primary or middle drag pans, wheel dollies. Only an allowed button
// or touch starts a gesture, and releases are consumed even when the client extent is unavailable;
// camera movement is suppressed until dimensions recover.

Culling_Gesture :: enum {
    NONE;
    ORBIT;
    PAN;
}

Culling_Input :: struct {
    native_drag: pointer_support.Pointer_Drag = .{ allowed_buttons = 5 };
    drag: pointer_support.Pointer_Drag;
    button: u32;
    gesture := Culling_Gesture.NONE;
    events: [..]pointer_support.Pointer_Event;
}

culling_pointer_event :: (input: *Culling_Input, orbit: *ogpu.Orbit,
                               event: pointer_support.Pointer_Event, height: float,
                               valid_extent: bool) {
    if event.kind == .WHEEL {
        // The source allows dolly while idle or rotating, never during a pan.
        if valid_extent && (input.gesture == .NONE || input.gesture == .ORBIT) {
            ogpu.dolly_orbit(orbit, event.wheel_delta);
        }
        return;
    }

    if event.kind == .DOWN {
        if input.drag.active return;

        // The shared tracker already ignores unlisted buttons for its own press; a right press
        // additionally must not claim an owner before a valid left/middle press arrives.
        initiating := event.source == .TOUCH ||
                      (event.buttons & (pointer_support.POINTER_LEFT |
                                        pointer_support.POINTER_MIDDLE)) != 0;
        if !initiating return;

        if event.source == .TOUCH {
            input.button = pointer_support.POINTER_LEFT;
            input.gesture = .ORBIT;
        } else if (event.buttons & pointer_support.POINTER_LEFT) != 0 {
            input.button = pointer_support.POINTER_LEFT;
            input.gesture = ifx event.shift then .PAN else .ORBIT;
        } else {
            input.button = pointer_support.POINTER_MIDDLE;
            input.gesture = .PAN;
        }
    }

    if event.kind == .UP {
        // Unrelated releases do not end another button's gesture.
        if input.button != 0 && event.button != culling_button_index(input.button) return;
        pointer_support.pointer_event_delta(*input.drag, event);
        if !input.drag.active {
            input.button = 0;
            input.gesture = .NONE;
        }
        return;
    }

    dx, dy, moved := pointer_support.pointer_event_delta(*input.drag, event);
    if !input.drag.active {
        input.button = 0;
        input.gesture = .NONE;
    }
    if !moved || !valid_extent return;

    // The press-time mode is latched; modifier changes during the drag do not switch it.
    if input.gesture == .PAN ogpu.pan_orbit(orbit, dx, dy, height);
    else if input.gesture == .ORBIT ogpu.rotate_orbit(orbit, dx, dy, height);
}

culling_clear_gesture :: (input: *Culling_Input) {
    pointer_support.pointer_drag_clear(*input.drag);
    input.button = 0;
    input.gesture = .NONE;
}

#scope_file
pointer_support :: #import "Example_Support";

culling_button_index :: (button: u32) -> u32 {
    if button == pointer_support.POINTER_MIDDLE return 1;
    return 0;
}
