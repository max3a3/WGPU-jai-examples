// Ordered native pointer events mapped to OGPU Orbit and the client's hover cursor.
//
// Repo mapping: primary drag orbits, Shift + primary or middle drag pans, wheel dollies. Hover
// updates on every move, with or without a held button. Capture/focus loss is a hover miss and
// clears the gesture.

Ray_Input :: struct {
    // The right button has no action, so it never starts or captures a drag.
    native_drag: pointer_support.Pointer_Drag = .{ allowed_buttons = 5 };
    drag: pointer_support.Pointer_Drag;
    // Button bit that owns the current gesture; 0 when no unowned press started one.
    button: u32;
    events: [..]pointer_support.Pointer_Event;
}

ray_pointer_event :: (input: *Ray_Input, orbit: *pointer_ogpu.Orbit,
                      client: *Raycasting, event: pointer_support.Pointer_Event, height: float) {
    if event.kind == .WHEEL {
        if !input.drag.active || input.button == pointer_support.POINTER_LEFT
            pointer_ogpu.dolly_orbit(orbit, event.wheel_delta);
        return;
    }

    if event.kind == .DOWN || event.kind == .MOVE {
        handle_move(client, event.x, event.y);
    }

    if event.kind == .CANCEL || event.kind == .LOST_CAPTURE {
        handle_leave(client);
    }

    if event.kind == .DOWN && !input.drag.active {
        input.button = 0;
        if event.source == .TOUCH input.button = pointer_support.POINTER_LEFT;
        else if (event.buttons & pointer_support.POINTER_LEFT) != 0 input.button = pointer_support.POINTER_LEFT;
        else if (event.buttons & pointer_support.POINTER_MIDDLE) != 0 input.button = pointer_support.POINTER_MIDDLE;
    }

    // An unrelated button release must not end the gesture a primary or middle press started.
    if event.kind == .UP && input.button != 0 && event.button != ray_button_index(input.button) return;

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

// Window focus loss clears both the gesture and the hover.
ray_handle_focus_loss :: (input: *Ray_Input, client: *Raycasting) {
    pointer_support.pointer_drag_clear(*input.drag);
    input.button = 0;
    handle_leave(client);
}

// Backends without a leave notification (and Win32 pointer exit without capture) can stop sending
// moves inside the client. The window-relative position makes that a hover miss.
ray_passive_hover :: (input: *Ray_Input, client: *Raycasting, window: pointer_window.Window_Type) {
    if input.drag.active || !client.has_cursor return;

    x, y, inside := pointer_window.get_mouse_pointer_position(window, false);

    if inside && x >= 0 && y >= 0 && x < client.client_width && y < client.client_height return;

    handle_leave(client);
}

#scope_file
pointer_support :: #import "Example_Support";
pointer_ogpu :: #import "OGPU";
pointer_window :: #import "Window_Creation";

ray_button_index :: (button: u32) -> u32 {
    if button == pointer_support.POINTER_MIDDLE return 1;
    return 0;
}
