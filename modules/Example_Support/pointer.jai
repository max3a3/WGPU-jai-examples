// Camera-independent ordered pointer input shared by the Phong and point-light examples.
//
// The state machine tracks one active pointer across ordered DOWN/MOVE/UP/CANCEL events. The Windows
// pump decodes legacy mouse coordinates and touch/pen pointer messages before they reach Jacket,
// and can publish each motion before the next button change. Other backends sample motion once per frame.
#import "Basic";
Input :: #import "Input";
#import "Window_Creation";

Pointer_Source :: enum { MOUSE; TOUCH }

Pointer_Kind :: enum { DOWN; MOVE; UP; CANCEL; LOST_CAPTURE; WHEEL }

Pointer_Event :: struct {
    kind: Pointer_Kind;
    source: Pointer_Source;
    pointer_id: u32;
    x, y: float;
    buttons: u32;
    wheel_delta: float; // Browser deltaY sign; opt in to ordered wheel events at the pump.
    // Event-time modifier and button index (0 primary, 1 middle, 2 right). UP events carry the
    // released button here because `buttons` holds only the buttons still held.
    shift: bool;
    button: u32;
}

POINTER_LEFT :: cast(u32) 1;
POINTER_RIGHT :: cast(u32) 2;
POINTER_MIDDLE :: cast(u32) 4;

Pointer_Motion :: struct {
    dx, dy: float;
    buttons: u32;
}

// Pass a reusable array to get ordered motion. The pump resets its count each frame.
// Ordinary keyboard, window, mouse button and wheel events remain in Input.events_this_frame.
// Pass `events` too for the same ordered absolute pointer events.

Pointer_Drag :: struct {
    allowed_buttons: u32 = POINTER_LEFT;
    mouse_buttons: u32;
    active := false;
    source: Pointer_Source;
    pointer_id: u32;
    previous_x, previous_y: float;
}

pointer_drag_clear :: (drag: *Pointer_Drag) {
    drag.active = false;
    drag.mouse_buttons = 0;
}

// Returns the orbit delta for one ordered pointer event. Press coordinates initialize the drag;
// moves from any other pointer, or from an inactive drag, are ignored.
pointer_event_delta :: (drag: *Pointer_Drag, event: Pointer_Event) -> dx: float, dy: float, moved: bool {
    if event.kind == .WHEEL return;
    if event.kind == .DOWN {
        if drag.active return;

        drag.active = true;
        drag.source = event.source;
        drag.pointer_id = event.pointer_id;
        drag.previous_x = event.x;
        drag.previous_y = event.y;
        return;
    }

    if event.kind == .MOVE {
        if !drag.active || drag.source != event.source || drag.pointer_id != event.pointer_id return;

        dx = event.x - drag.previous_x;
        dy = event.y - drag.previous_y;
        drag.previous_x = event.x;
        drag.previous_y = event.y;
        moved = true;
        return;
    }

    if drag.active && drag.source == event.source && drag.pointer_id == event.pointer_id {
        pointer_drag_clear(drag);
    }
}

poll_events :: () {
    Input.update_window_events();
}

#if OS == .WINDOWS {
Windows :: #import "Windows";
pointer_user32 :: #library,system "user32";

pointer_get_capture :: () -> Windows.HWND #foreign pointer_user32 "GetCapture";
pointer_get_pointer_type :: (pointer_id: u32, pointer_type: *u32) -> Windows.BOOL
    #foreign pointer_user32 "GetPointerType";

POINTER_WM_CAPTURECHANGED :: 0x0215;
POINTER_WM_POINTERUPDATE :: 0x0245;
POINTER_WM_POINTERDOWN :: 0x0246;
POINTER_WM_POINTERUP :: 0x0247;
POINTER_WM_POINTERCAPTURECHANGED :: 0x024C;
POINTER_INCONTACT :: 0x0004;
POINTER_CANCELED :: 0x8000;
POINTER_TOUCH :: 2;
POINTER_PEN :: 3;

// shortcut: mirrors Jacket 0.35.3's Windows pump, re-review after stdlib input upgrades.
// Replaces Jacket's Windows pump so pointer messages are decoded before dispatch. Mouse messages
// still go through Input.MyWindowProc for its normal button and window events; touch/pen pointer
// messages are consumed here because Jacket's window procedure does not handle them.
pointer_update_window_events :: (window: Window_Type, drag: *Pointer_Drag,
                                 motions: *[..] Pointer_Motion = null,
                                  events: *[..] Pointer_Event = null, ordered_wheel := false) -> dx: float, dy: float, moved: bool {
    if motions motions.count = 0;
    if events events.count = 0;
    Input.input_per_frame_event_and_flag_update();
    message: Windows.MSG;

    while Windows.PeekMessageW(*message, null, 0, 0, Windows.PM_REMOVE) != 0 {
        if message.message == Windows.WM_QUIT {
            event: Input.Event;
            event.type = .QUIT;
            array_add(*Input.events_this_frame, event);
            continue;
        }

        owned := false;
        step_dx: float;
        step_dy: float;
        step_moved := false;

        if message.hwnd == window {
            if ordered_wheel && events && message.message == Windows.WM_MOUSEWHEEL {
                array_add(events, Pointer_Event.{ kind = .WHEEL, source = .MOUSE,
                    wheel_delta = -cast(float) pointer_signed_word(cast(u64) message.wParam >> 16),
                });
            }
            if message.message == Windows.WM_KILLFOCUS {
                if events && drag.active array_add(events, Pointer_Event.{
                    kind = .LOST_CAPTURE, source = drag.source, pointer_id = drag.pointer_id,
                    x = drag.previous_x, y = drag.previous_y, buttons = drag.mouse_buttons,
                });
                pointer_drag_clear(drag);
                if pointer_get_capture() == window Windows.ReleaseCapture();
            }

            owned, step_dx, step_dy, step_moved = pointer_windows_message(window, message, drag, events);
        }

        if !owned {
            Windows.TranslateMessage(*message);
            Windows.DispatchMessageW(*message);
        }

        dx += step_dx;
        dy += step_dy;
        if step_moved {
            moved = true;
            if motions {
                buttons := ifx drag.source == .MOUSE then drag.mouse_buttons else POINTER_LEFT;
                array_add(motions, .{ step_dx, step_dy, buttons });
            }
        }
    }

    return dx, dy, moved;
}

pointer_windows_message :: (window: Window_Type, message: Windows.MSG,
                            drag: *Pointer_Drag, events: *[..] Pointer_Event) -> owned: bool, dx: float, dy: float, moved: bool {
    is_down := message.message == Windows.WM_LBUTTONDOWN || message.message == Windows.WM_RBUTTONDOWN || message.message == Windows.WM_MBUTTONDOWN;
    is_up := message.message == Windows.WM_LBUTTONUP || message.message == Windows.WM_RBUTTONUP || message.message == Windows.WM_MBUTTONUP;

    if is_down || is_up || message.message == Windows.WM_MOUSEMOVE {
        bits := cast(u64) (message.lParam & 0xffff_ffff);
        event := Pointer_Event.{
            source = .MOUSE,
            x = cast(float) pointer_signed_word(bits),
            y = cast(float) pointer_signed_word(bits >> 16),
        };
        button := ifx message.message == Windows.WM_RBUTTONDOWN || message.message == Windows.WM_RBUTTONUP
                  then POINTER_RIGHT else POINTER_LEFT;
        if message.message == Windows.WM_MBUTTONDOWN || message.message == Windows.WM_MBUTTONUP button = POINTER_MIDDLE;

        if is_down && (drag.allowed_buttons & button) != 0 {
            pointer_mouse_press(drag, event, button);
            if drag.mouse_buttons != 0 && pointer_get_capture() != window Windows.SetCapture(window);
        } else if is_up {
            event.kind = .UP;
            if drag.active && drag.source == .MOUSE && (drag.mouse_buttons & button) != 0 {
                drag.mouse_buttons &= ~button;
                if drag.mouse_buttons == 0 {
                    pointer_drag_clear(drag);
                    if pointer_get_capture() == window Windows.ReleaseCapture();
                }
            }
        } else if message.message == Windows.WM_MOUSEMOVE {
            event.kind = .MOVE;
            event.buttons = drag.mouse_buttons;
            dx, dy, moved = pointer_event_delta(drag, event);
        }

        if is_down {
            event.buttons = button;
            event.button = pointer_button_index(button);
        } else if is_up {
            event.buttons = drag.mouse_buttons;
            event.button = pointer_button_index(button);
        }
        event.shift = pointer_shift_down();
        if events array_add(events, event);
        return false, dx, dy, moved;
    }

    if message.message == POINTER_WM_CAPTURECHANGED {
        if drag.active && drag.source == .MOUSE {
            if events array_add(events, Pointer_Event.{
                kind = .LOST_CAPTURE, source = .MOUSE, pointer_id = drag.pointer_id,
                buttons = drag.mouse_buttons,
            });
            pointer_drag_clear(drag);
        }
        return false, 0, 0, false;
    }

    if message.message != POINTER_WM_POINTERUPDATE && message.message != POINTER_WM_POINTERDOWN &&
       message.message != POINTER_WM_POINTERUP && message.message != POINTER_WM_POINTERCAPTURECHANGED {
        return false, 0, 0, false;
    }

    pointer_id := cast(u32) (message.wParam & 0xffff);

    if message.message == POINTER_WM_POINTERCAPTURECHANGED &&
       drag.active && drag.source == .TOUCH && drag.pointer_id == pointer_id {
        if events array_add(events, Pointer_Event.{
            kind = .LOST_CAPTURE, source = .TOUCH, pointer_id = pointer_id,
        });
        pointer_drag_clear(drag);
        return true, 0, 0, false;
    }

    pointer_type: u32;

    if pointer_get_pointer_type(pointer_id, *pointer_type) == 0 ||
       (pointer_type != POINTER_TOUCH && pointer_type != POINTER_PEN) {
        return false, 0, 0, false;
    }

    event := Pointer_Event.{ source = .TOUCH, pointer_id = pointer_id };

    if message.message == POINTER_WM_POINTERCAPTURECHANGED {
        event.kind = .LOST_CAPTURE;
        if events array_add(events, event);
        dx, dy, moved = pointer_event_delta(drag, event);
        return true, dx, dy, moved;
    }

    point: Windows.POINT;
    bits := cast(u64) (message.lParam & 0xffff_ffff);
    point.x = pointer_signed_word(bits);
    point.y = pointer_signed_word(bits >> 16);

    if Windows.ScreenToClient(window, *point) == 0 return true, 0, 0, false;

    event.x = cast(float) point.x;
    event.y = cast(float) point.y;
    flags := cast(u32) ((message.wParam >> 16) & 0xffff);
    event.buttons = flags;

    if message.message == POINTER_WM_POINTERDOWN {
        event.kind = .DOWN;
    } else if message.message == POINTER_WM_POINTERUP {
        event.kind = .UP;
        if (flags & POINTER_CANCELED) != 0 event.kind = .CANCEL;
    } else {
        if (flags & POINTER_INCONTACT) == 0 return true, 0, 0, false;
        event.kind = .MOVE;
    }

    if events array_add(events, event);
    dx, dy, moved = pointer_event_delta(drag, event);
    return true, dx, dy, moved;
}

#scope_file

pointer_signed_word :: (packed: u64) -> s32 {
    value := cast(s32) (packed & 0xffff);
    if value >= 0x8000 value -= 0x10000;
    return value;
}

POINTER_VK_SHIFT :: 0x10;

pointer_shift_down :: () -> bool {
    return (Windows.GetKeyState(POINTER_VK_SHIFT) & 0x8000) != 0;
}

pointer_button_index :: (button: u32) -> u32 {
    if button == POINTER_MIDDLE return 1;
    if button == POINTER_RIGHT return 2;
    return 0;
}
} else {
// shortcut: sampled backends lose within-frame drags and touch lifecycle, upgrade when the backend
// exposes ordered pointer events. Require a fresh START transition so a held button cannot start a
// phantom drag.
pointer_update_window_events :: (window: Window_Type, drag: *Pointer_Drag,
                                 motions: *[..] Pointer_Motion = null,
                                  events: *[..] Pointer_Event = null, ordered_wheel := false) -> dx: float, dy: float, moved: bool {
    if motions motions.count = 0;
    if events events.count = 0;
    poll_events();

    for event: Input.events_this_frame {
        if ordered_wheel && events && event.type == .MOUSE_WHEEL array_add(events, Pointer_Event.{
            kind = .WHEEL, source = .MOUSE, wheel_delta = -cast(float) event.wheel_delta,
        });
        if event.type == .WINDOW && event.window_event_type == .LOST_FOCUS {
            if events && drag.active array_add(events, Pointer_Event.{
                kind = .LOST_CAPTURE, source = drag.source, pointer_id = drag.pointer_id,
                x = drag.previous_x, y = drag.previous_y, buttons = drag.mouse_buttons,
            });
            pointer_drag_clear(drag);
            return;
        }
    }

    mouse_x, mouse_y, mouse_ok := get_mouse_pointer_position(window, false);
    if !mouse_ok {
        if events && drag.active array_add(events, Pointer_Event.{
            kind = .LOST_CAPTURE, source = drag.source, pointer_id = drag.pointer_id,
            x = drag.previous_x, y = drag.previous_y, buttons = drag.mouse_buttons,
        });
        pointer_drag_clear(drag);
        return;
    }

    left := Input.input_button_states[Input.Key_Code.MOUSE_BUTTON_LEFT];
    right := Input.input_button_states[Input.Key_Code.MOUSE_BUTTON_RIGHT];
    middle := Input.input_button_states[Input.Key_Code.MOUSE_BUTTON_MIDDLE];
    previous_buttons := drag.mouse_buttons;
    held: u32;
    pressed: u32;
    if (left & .DOWN) != 0 held |= POINTER_LEFT;
    if (right & .DOWN) != 0 held |= POINTER_RIGHT;
    if (middle & .DOWN) != 0 held |= POINTER_MIDDLE;
    if (left & .START) != 0 && (held & POINTER_LEFT) != 0 pressed |= POINTER_LEFT;
    if (right & .START) != 0 && (held & POINTER_RIGHT) != 0 pressed |= POINTER_RIGHT;
    if (middle & .START) != 0 && (held & POINTER_MIDDLE) != 0 pressed |= POINTER_MIDDLE;
    started := pressed & drag.allowed_buttons;
    drag.mouse_buttons &= held;

    pointer := Pointer_Event.{
        source = .MOUSE, x = cast(float) mouse_x, y = cast(float) mouse_y, buttons = held,
        shift = (Input.input_button_states[Input.Key_Code.SHIFT] & .DOWN) != 0,
    };
    if pressed != 0 {
        if (pressed & POINTER_MIDDLE) != 0 pointer.button = 1;
        if events array_add(events, pointer);
        if started != 0 pointer_mouse_press(drag, pointer, started);
    } else if drag.mouse_buttons != 0 {
        pointer.kind = .MOVE;
        if events array_add(events, pointer);
        dx, dy, moved = pointer_event_delta(drag, pointer);
        if moved && motions array_add(motions, .{ dx, dy, drag.mouse_buttons });
    } else {
        if previous_buttons != 0 {
            pointer.kind = .UP;
            pointer.buttons = held;
            if (previous_buttons & POINTER_MIDDLE) != 0 pointer.button = 1;
            else if (previous_buttons & POINTER_RIGHT) != 0 pointer.button = 2;
            if events array_add(events, pointer);
        } else if events {
            pointer.kind = .MOVE;
            array_add(events, pointer);
        }
        pointer_drag_clear(drag);
    }

    return dx, dy, moved;
}
}

#scope_file

pointer_mouse_press :: (drag: *Pointer_Drag, event: Pointer_Event, buttons: u32) {
    if drag.active && drag.source != .MOUSE return;

    if !drag.active {
        press := event;
        press.kind = .DOWN;
        pointer_event_delta(drag, press);
    }
    if (drag.mouse_buttons & buttons) == 0 {
        drag.previous_x = event.x;
        drag.previous_y = event.y;
    }
    drag.mouse_buttons |= buttons;
}
