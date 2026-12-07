#import "Basic";

Frame_Clock :: struct {
    last_ns: s64 = -1;
    elapsed_ns: s64;
}

// Rebase after a backwards sample. Invalid samples hold time and end the current interval.
clock_sample :: (clock: *Frame_Clock, now_ns: s64, valid: bool, quantize_ms := false) -> elapsed_seconds: float, delta_seconds: float {
    delta_ns: s64;
    if valid {
        if quantize_ms now_ns = (now_ns / 1_000_000) * 1_000_000;
        if clock.last_ns >= 0 && now_ns > clock.last_ns delta_ns = now_ns - clock.last_ns;
        clock.last_ns = now_ns;
        clock.elapsed_ns += delta_ns;
    } else {
        clock.last_ns = -1;
    }

    return cast(float) clock.elapsed_ns / 1_000_000_000.0,
           cast(float) delta_ns / 1_000_000_000.0;
}

clock_tick :: (clock: *Frame_Clock, quantize_ms := false) -> elapsed_seconds: float, delta_seconds: float {
    now_ns, valid := to_nanoseconds(current_time_monotonic());
    return clock_sample(clock, now_ns, valid, quantize_ms);
}
