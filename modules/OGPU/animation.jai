// Clip playback over stable Transform pointers, ported from ogpu Animation.js.
//
// `elapsed` is measured in frames and advanced by the caller. A clip borrows its keyframe arrays;
// whoever decodes them must keep them alive for as long as the animation is used. Sampling wraps
// over the whole frame count (frame N == frame 0), so the last frame blends back into the first.

Animation_Keyframe :: struct {
    position: [] float;   // 3 floats per transform
    quaternion: [] float; // 4 floats per transform, xyzw
    scale: [] float;      // 3 floats per transform
}

Animation_Clip :: struct {
    frames: [..] Animation_Keyframe;
}

Animation_Options :: struct {
    label := "animation";
    clip: *Animation_Clip;
    transforms: [] *Transform;
    loop := true;
}

Animation :: struct {
    label: string;
    clip: *Animation_Clip;
    transforms: [..] *Transform;
    loop: bool;
    elapsed: float;
    weight := 1.0;
    // `fps_set` tracks initialization separately so fps 0 can pause playback.
    fps_value: float;
    fps_set: bool;
    alive: bool;
}

// Validates the clip and every target before touching `animation`, so a failed init leaves the
// object empty and safe to destroy. A live animation must be destroyed before it is reinitialized.
init_animation :: (animation: *Animation, options: Animation_Options) -> bool {
    if !animation return false;

    if animation.alive {
        log_error("OGPU: animation '%' is already initialized", animation.label);
        return false;
    }

    if !options.clip || options.clip.frames.count == 0 {
        log_error("OGPU: an animation needs a clip with at least one frame");
        return false;
    }

    if options.transforms.count == 0 {
        log_error("OGPU: an animation needs at least one transform");
        return false;
    }

    for transform: options.transforms {
        if !transform {
            log_error("OGPU: animation '%' has a null transform", options.label);
            return false;
        }
    }

    for frame, index: options.clip.frames {
        if frame.position.count != options.transforms.count * 3 ||
           frame.quaternion.count != options.transforms.count * 4 ||
           frame.scale.count != options.transforms.count * 3 {
            log_error("OGPU: animation '%' frame % does not match % transforms", options.label, index,
                      options.transforms.count);
            return false;
        }
    }

    animation.* = .{};
    success: bool;
    defer { if !success destroy_animation(animation); }

    animation.label = options.label;
    for transform: options.transforms array_add(*animation.transforms, transform);
    animation.clip = options.clip;
    animation.loop = options.loop;
    animation.alive = true;
    success = true;

    return true;
}

destroy_animation :: (animation: *Animation) {
    if !animation return;
    array_free(animation.transforms);
    animation.* = .{};
}

animation_set_fps :: (animation: *Animation, fps: float) {
    animation.fps_value = fps;
    animation.fps_set = true;
}

// The checked getter; the caller advances `elapsed` by `delta * fps`. A set fps of 0 pauses.
animation_fps :: (animation: *Animation) -> fps: float, success: bool {
    if !animation.fps_set {
        log_error("OGPU: animation '%' has no fps; call animation_set_fps first", animation.label);
        return 0.0, false;
    }
    return animation.fps_value, true;
}

animation_frame_count :: (animation: *Animation) -> s64 {
    if !animation.alive return 0;
    return animation.clip.frames.count;
}

// Samples the clip and blends the result into every target. The first clip of a blend forces its
// pose (weight 1); later clips blend by their share of `total_weight`. Non-finite state, a negative
// elapsed frame and a zero or non-finite total weight are reported instead of posing garbage.
animation_update :: (animation: *Animation, total_weight := 1.0, is_set := false) -> bool {
    if !animation.alive return false;

    if !is_finite(animation.elapsed) {
        log_error("OGPU: animation '%' has a non-finite elapsed value", animation.label);
        return false;
    }

    if !is_finite(animation.weight) || animation.weight < 0.0 {
        log_error("OGPU: animation '%' has an invalid weight %", animation.label, animation.weight);
        return false;
    }

    weight := 1.0;
    if !is_set {
        if !is_finite(total_weight) || total_weight <= 0.0 {
            log_error("OGPU: animation '%' has no remaining blend weight", animation.label);
            return false;
        }
        weight = animation.weight / total_weight;
    }

    frame_count := animation.clip.frames.count;

    if animation.loop {
        animation.elapsed = fmod_cycling(animation.elapsed, cast(float) frame_count);
    } else {
        animation.elapsed = max(0.0, min(animation.elapsed, cast(float) (frame_count - 1)));
    }

    frame := cast(s64) floor(animation.elapsed);
    if frame < 0 || frame >= frame_count {
        log_error("OGPU: animation '%' sampled frame % of %", animation.label, frame, frame_count);
        return false;
    }

    blend := animation.elapsed - cast(float) frame;
    current := animation.clip.frames[frame];
    next := animation.clip.frames[(frame + 1) % frame_count];

    for transform, index: animation.transforms {
        p := index * 3;
        q := index * 4;
        position := Vec3.{ current.position[p], current.position[p + 1], current.position[p + 2] };
        rotation := Quat.{ current.quaternion[q], current.quaternion[q + 1],
                           current.quaternion[q + 2], current.quaternion[q + 3] };
        scale := Vec3.{ current.scale[p], current.scale[p + 1], current.scale[p + 2] };

        if blend > 0.0 {
            position = lerp(position, Vec3.{ next.position[p], next.position[p + 1],
                                            next.position[p + 2] }, blend);
            rotation = slerp(rotation, Quat.{ next.quaternion[q], next.quaternion[q + 1],
                                              next.quaternion[q + 2], next.quaternion[q + 3] }, blend);
            scale = lerp(scale, Vec3.{ next.scale[p], next.scale[p + 1], next.scale[p + 2] }, blend);
        }

        // Forcing or fully weighting a clip assigns the sample exactly. Interpolating towards an
        // identical pose can drift in low bits and make an unchanged pose look dirty.
        if weight >= 1.0 {
            set_position(transform, position);
            set_quaternion(transform, rotation);
            set_scale(transform, scale);
        } else if weight > 0.0 {
            set_position(transform, lerp(transform.position, position, weight));
            set_quaternion(transform, slerp(transform.quaternion, rotation, weight));
            set_scale(transform, lerp(transform.scale, scale, weight));
        }
    }

    return true;
}
