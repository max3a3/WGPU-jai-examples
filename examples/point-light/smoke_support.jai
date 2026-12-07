// Offscreen targets, readback, pixel helpers and the per-face shadow fixture for the point-light
// smoke test. Loaded after `frame.jai`.
#import "Basic";
#import "Math";
#import "Extensions/WebGPU";

SMOKE_FORMAT :: WGPUTextureFormat.RGBA8Unorm;

SMOKE_CLEAR :: s32.[0, 0, 0];

Point_Light_Frame :: struct {
    targets: Point_Light_Targets;
    readable: tgpu.Texture;
    width: s32;
    height: s32;
}

make_point_light_frame :: (root: *tgpu.Root, width, height: s32) -> frame: Point_Light_Frame, success: bool {
    frame.width = width;
    frame.height = height;
    frame.targets, success = create_point_light_targets(root, width, height, SMOKE_FORMAT);

    if !success return .{}, false;

    frame.readable, success = tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = SMOKE_FORMAT,
        usage = .RenderAttachment | .CopySrc,
        label = "point light readable resolve target",
    });

    if !success return .{}, false;

    return frame, true;
}

release_point_light_frame :: (frame: *Point_Light_Frame) {
    tgpu.release(*frame.readable);
    release_point_light_targets(*frame.targets);
}

// Draws a full point-light frame into the readable resolve texture and reads it back. `single_resolve`
// selects the final-only resolve chain; off uses the reference's two-resolve route.
smoke_render :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                 scene: *Point_Light_Scene, frame: *Point_Light_Frame,
                 single_resolve := true) -> [] u8 {
    if draw_point_light(scene, *frame.targets, resolve_view = frame.readable.native_view,
                        single_resolve = single_resolve) != .Drawn {
        log_error("point light smoke: draw failed");
        return .[];
    }

    return webgpu_read_texture(instance, device, root.queue, frame.readable.native_texture,
                               frame.width, frame.height);
}

// --- Pixel helpers -----------------------------------------------------------------------------

pixel_at :: (pixels: [] u8, width: s64, x: s64, y: s64) -> [4] s32 {
    base := (y * width + x) * 4;

    return .[cast(s32) pixels[base], cast(s32) pixels[base + 1], cast(s32) pixels[base + 2],
             cast(s32) pixels[base + 3]];
}

pixel_near :: (pixels: [] u8, base: s64, rgb: [3] s32, tolerance: s32) -> bool {
    return near_value(cast(s32) pixels[base], rgb[0], tolerance) &&
           near_value(cast(s32) pixels[base + 1], rgb[1], tolerance) &&
           near_value(cast(s32) pixels[base + 2], rgb[2], tolerance) &&
           near_value(cast(s32) pixels[base + 3], 255, tolerance);
}

pixel_matches :: (pixel: [4] s32, rgb: [3] s32, tolerance: s32) -> bool {
    return near_value(pixel[0], rgb[0], tolerance) && near_value(pixel[1], rgb[1], tolerance) &&
           near_value(pixel[2], rgb[2], tolerance) && near_value(pixel[3], 255, tolerance);
}

near_value :: (value, expected, tolerance: s64) -> bool {
    return abs(value - expected) <= tolerance;
}

// True when any pixel in a square around `centre` is within `tolerance` of `rgb`.
has_colour_near :: (pixels: [] u8, width, height, centre_x, centre_y, radius: s64,
                    rgb: [3] s32, tolerance: s32) -> bool {
    for y: centre_y - radius..centre_y + radius {
        if y < 0 || y >= height continue;

        for x: centre_x - radius..centre_x + radius {
            if x < 0 || x >= width continue;
            if pixel_near(pixels, (y * width + x) * 4, rgb, tolerance) return true;
        }
    }

    return false;
}

// The nearest pixel for a world position under `view_projection`.
project_to_pixel :: (view_projection: Mat4, world: Vector3, width, height: s32) -> [2] s64 {
    clip := view_projection * xyzw(world.x, world.y, world.z, 1.0);
    ndc_x := clip.x / clip.w;
    ndc_y := clip.y / clip.w;
    x := cast(s64) ((ndc_x * 0.5 + 0.5) * cast(float) width);
    y := cast(s64) ((0.5 - ndc_y * 0.5) * cast(float) height);

    if x < 0 x = 0;
    if x > width - 1 x = width - 1;
    if y < 0 y = 0;
    if y > height - 1 y = height - 1;

    return .[x, y];
}

// Pixels that are not the black clear colour.
covered_pixels :: (pixels: [] u8) -> s64 {
    covered: s64;

    for pixel_index: 0..pixels.count / 4 - 1 {
        base := pixel_index * 4;

        if pixels[base] > 16 || pixels[base + 1] > 16 || pixels[base + 2] > 16 covered += 1;
    }

    return covered;
}

// True when some pixel has the scene's warm base colour rather than the black clear.
has_warm_pixel :: (pixels: [] u8) -> bool {
    for pixel_index: 0..pixels.count / 4 - 1 {
        base := pixel_index * 4;
        red := cast(s32) pixels[base];
        green := cast(s32) pixels[base + 1];
        blue := cast(s32) pixels[base + 2];

        if red > 40 && red > green + 10 && green > blue + 5 return true;
    }

    return false;
}

frames_differ :: (a, b: [] u8, tolerance: s32) -> s64 {
    if a.count != b.count return -1;

    differing: s64;

    for index: 0..a.count - 1 {
        if near_value(cast(s64) a[index], cast(s64) b[index], cast(s64) tolerance) continue;
        differing += 1;
    }

    return differing;
}

// Pixels whose green channel is strictly between the shadowed and the fully lit values.
intermediate_pixels :: (pixels: [] u8, width, height: s32) -> s64 {
    intermediate: s64;

    for pixel_index: 0..cast(s64) width * cast(s64) height - 1 {
        green := cast(s64) pixels[pixel_index * 4 + 1];

        if green > 25 && green < 120 intermediate += 1;
    }

    return intermediate;
}

// --- Per-face shadow fixture -------------------------------------------------------------------

// An orthonormal perpendicular pair for a face direction.
point_light_arm_basis :: (direction: Vector3) -> u: Vector3, v: Vector3 {
    if abs(direction.y) > 0.5 return xyz(1, 0, 0), xyz(0, 0, 1);
    if abs(direction.x) > 0.5 return xyz(0, 0, 1), xyz(0, 1, 0);
    return xyz(1, 0, 0), xyz(0, 1, 0);
}

// The receiver is a wide slab facing the light, thin along `direction`. Its near face (toward the
// light) carries the -direction normal, which is what the main shader lights.
point_light_receiver_matrix :: (centre, direction, u, v: Vector3) -> Mat4 {
    matrix: Mat4;

    matrix.values[0] = u.x * 6.0;
    matrix.values[1] = u.y * 6.0;
    matrix.values[2] = u.z * 6.0;
    matrix.values[3] = 0.0;

    matrix.values[4] = v.x * 6.0;
    matrix.values[5] = v.y * 6.0;
    matrix.values[6] = v.z * 6.0;
    matrix.values[7] = 0.0;

    matrix.values[8] = -direction.x * 0.1;
    matrix.values[9] = -direction.y * 0.1;
    matrix.values[10] = -direction.z * 0.1;
    matrix.values[11] = 0.0;

    matrix.values[12] = centre.x;
    matrix.values[13] = centre.y;
    matrix.values[14] = centre.z;
    matrix.values[15] = 1.0;

    return matrix;
}

// A camera between the light and the receiver, offset sideways so the blocker behind it does not
// cover the measured point.
point_light_arm_camera :: (direction, u, v: Vector3, width, height: s32) -> Point_Light_Camera_Data {
    light := point_light_position();
    eye := light + direction * 3.5 + u * 2.0;
    target := light + direction * 4.95;
    projection := perspective(PI / 4.0, cast(float) width / cast(float) height, 0.1, 1000.0);
    data: Point_Light_Camera_Data;
    data.view_projection = multiply(projection, lookAt(eye, target, v));

    return data;
}

// Fills the first two instance records with the blocker and the receiver and uploads the array.
point_light_upload_arm :: (root: *tgpu.Root, scene: *Point_Light_Scene,
                           direction, u, v, blocker_offset: Vector3) -> bool {
    light := point_light_position();
    blocker := multiply(translation(light + direction * 2.0 + blocker_offset),
                        scaling(xyz(0.5, 0.5, 0.5)));
    receiver := point_light_receiver_matrix(light + direction * 5.0, direction, u, v);

    scene.instances[0] = point_light_instance(blocker);
    scene.instances[1] = point_light_instance(receiver);

    for index: 2..POINT_LIGHT_INSTANCE_COUNT - 1 {
        scene.instances[index] = point_light_instance(
            scaling(xyz(0.001, 0.001, 0.001)));
    }

    return tgpu.write(root, scene.instance_buffer, scene.instances);
}

#scope_file

tgpu :: #import "T_WGPU";
