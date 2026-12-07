// Native events feed Orbit's deltas; renderer and scene policy stay in the client.

Scene_Input :: struct {
    native_drag: scene_input_support.Pointer_Drag = .{ allowed_buttons = 7 };
    drag: scene_input_support.Pointer_Drag;
    button: u32;
    events: [..] scene_input_support.Pointer_Event;
}

scene_pointer_event :: (input: *Scene_Input, orbit: *scene_input_ogpu.Orbit,
                        event: scene_input_support.Pointer_Event, height: float) {
    if event.kind == .WHEEL {
        if !input.drag.active || input.button == scene_input_support.POINTER_LEFT
            scene_input_ogpu.dolly_orbit(orbit, event.wheel_delta);
        return;
    }
    if event.kind == .DOWN {
        if input.drag.active return;
        input.button = ifx event.source == .TOUCH then scene_input_support.POINTER_LEFT else event.buttons;
    }
    dx, dy, moved := scene_input_support.pointer_event_delta(*input.drag, event);
    if !moved return;
    if input.button == scene_input_support.POINTER_LEFT scene_input_ogpu.rotate_orbit(orbit, dx, dy, height);
    if input.button == scene_input_support.POINTER_MIDDLE scene_input_ogpu.dolly_orbit(orbit, dy);
    if input.button == scene_input_support.POINTER_RIGHT scene_input_ogpu.pan_orbit(orbit, dx, dy, height);
}

#scope_file
scene_input_support :: #import "Example_Support";
scene_input_ogpu :: #import "OGPU";
