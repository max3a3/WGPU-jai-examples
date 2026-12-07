// Scene setup, GPU buffers and groups, the reset shader, parity selection, frame update, resize and
// cleanup, mirroring `scene.ts`.
#import "Basic";
#import "Math";
#import "Input";
#import "String";
#import "Extensions/WebGPU";
#import "WGPU_Matrix";
support :: #import "Example_Support";

FISH_INIT_PRESET_SECONDS :: 0.3;

FISH_PRESET_DEFAULT :: Fish_Behavior.{ 0.3, 0.0006, 0.3, 0.01, 0.5, 0.0013 };

FISH_PRESET_INIT :: Fish_Behavior.{ 0.2, 0.1, 0.5, 1.0, 0.3, 0.013 };

// Reset writes a fresh record to both buffers from one guarded dispatch. The generator is a
// documented xoroshiro64** sequence; `@typegpu/noise` is not checked in, so the seed hash is local.
FISH_RESET_PARAMS_WGSL :: #run tprint(#string WGSL
const fishModelScale = %;
const aquariumSize = vec3f(%, %, %);
WGSL,
    FISH_MODEL_SCALE, AQUARIUM_SIZE.x, AQUARIUM_SIZE.y, AQUARIUM_SIZE.z);

FISH_RESET_WGSL :: #string WGSL
fn rotl(value: u32, shift: u32) -> u32 {
    return (value << shift) | (value >> (32u - shift));
}

fn hashU32(value: u32) -> u32 {
    var h = value;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

struct RandState {
    s0: u32,
    s1: u32,
};

fn randSeed(index: u32, value: f32) -> RandState {
    let lo = hashU32(index ^ 0x9e3779b9u);
    let hi = hashU32(bitcast<u32>(value) ^ 0x85ebca6bu);
    return RandState(max(lo, 1u), max(hi, 1u));
}

fn randNext(state: ptr<function, RandState>) -> f32 {
    let s0 = (*state).s0;
    let s1 = (*state).s1;
    let result = rotl(s1 * 0x9e3779bbu, 5u) * 5u;
    let nextS1 = s1 ^ s0;
    (*state).s0 = rotl(s0, 26u) ^ nextS1 ^ (nextS1 << 9u);
    (*state).s1 = rotl(nextS1, 13u);
    return f32(result) / 4294967296.0;
}

fn update(index: u32) {
    var state = randSeed(index, seed);

    let posX = randNext(&state) * aquariumSize.x - aquariumSize.x / 2.0;
    let posY = randNext(&state) * aquariumSize.y - aquariumSize.y / 2.0;
    let posZ = randNext(&state) * aquariumSize.z - aquariumSize.z / 2.0;
    let dirX = randNext(&state) * 0.1 - 0.05;
    let dirY = randNext(&state) * 0.1 - 0.05;
    let dirZ = randNext(&state) * 0.1 - 0.05;
    let scale = fishModelScale * (1.0 + (randNext(&state) - 0.5) * 0.8);
    let variant = randNext(&state);

    var data: ModelData;
    data.position = vec3f(posX, posY, posZ);
    data.direction = vec3f(dirX, dirY, dirZ);
    data.scale = scale;
    data.variant = variant;
    data.applySinWave = 1u;
    data.applySeaFog = 1u;
    data.applySeaDesaturation = 1u;

    buffer0[index] = data;
    buffer1[index] = data;
}
WGSL

FISH_RESET_SOURCE :: #run String.join(FISH_RESET_PARAMS_WGSL, "\n", FISH_RESET_WGSL);

Fish_Scene :: struct {
    fish_count: s64;
    renderer: Fish_Renderer;
    fish_model: Fish_Model;
    floor_model: Fish_Model;
    fish_buffers: [2] tgpu.Mutable(ModelData);
    floor_buffer: tgpu.Mutable(ModelData);
    render_layout: tgpu.Shared_Bind_Group_Layout;
    compute_layout: tgpu.Shared_Bind_Group_Layout;
    sampler: tgpu.Sampler;
    camera: tgpu.Typed_Uniform(Camera);
    mouse_ray: tgpu.Typed_Uniform(Line3);
    time_passed: tgpu.Typed_Uniform(float32);
    current_time: tgpu.Typed_Uniform(float32);
    fish_behavior: tgpu.Typed_Uniform(Fish_Behavior);
    seed: tgpu.Typed_Uniform(float32);
    render_floor_group: tgpu.BindGroup;
    render_fish_groups: [2] tgpu.BindGroup;
    compute_groups: [2] tgpu.BindGroup;
    compute_pipeline: tgpu.Compute_Pipeline;
    reset_pipeline: tgpu.Guarded_Compute_Pipeline;
    dispatches: [2] tgpu.Compute_Dispatch;
    // Camera: a fixed eye that moves its target, as upstream. The view and projection are cached
    // until the target or aspect changes; the uniform is uploaded only while dirty.
    camera_position: Vector3;
    target: Vector3;
    view: Mat4;
    projection: Mat4;
    camera_dirty: bool;
    yaw: float;
    pitch: float;
    radius: float;
    aspect: float;
    odd: bool;
    speed_multiplier: float;
    preset_deadline: float;
    has_preset_deadline: bool;
}

fish_camera_value :: (scene: *Fish_Scene) -> Camera {
    value: Camera;
    value.position = vec4_xyz(scene.camera_position, 1.0);
    value.targetPos = vec4_xyz(scene.target, 1.0);
    value.view = scene.view;
    value.projection = scene.projection;
    return value;
}

// Uploads the camera only when its view or projection changed.
fish_upload_camera :: (root: *tgpu.Root, scene: *Fish_Scene) -> bool {
    if !scene.camera_dirty return true;
    if !tgpu.write(root, scene.camera, fish_camera_value(scene)) return false;
    scene.camera_dirty = false;
    return true;
}

vec4_xyz :: (value: Vector3, w: float) -> Vector4 {
    return .{ value.x, value.y, value.z, w };
}

// Creates every persistent resource, both pipelines and the initial groups. `fish_count` is the
// logical school size; the smoke uses a smaller fixture.
fish_create :: (root: *tgpu.Root, format: WGPUTextureFormat, fish_count: s64,
                width, height: s32) -> scene: Fish_Scene, success: bool {
    if fish_count <= 0 || fish_count > FISH_AMOUNT {
        log_error("3d fish: the fish count % must be in 1..%", fish_count, FISH_AMOUNT);
        return .{}, false;
    }

    scene.fish_count = fish_count;

    scene.fish_model, success = load_fish_model(root, FISH_MODEL_PATH, FISH_TEXTURE_PATH);
    if !success { fish_release(*scene); return .{}, false; }

    scene.floor_model, success = load_fish_model(root, FLOOR_MODEL_PATH, FLOOR_TEXTURE_PATH);
    if !success { fish_release(*scene); return .{}, false; }

    scene.fish_buffers[0], success = tgpu.createMutable(root, ModelData, fish_count);
    if !success { fish_release(*scene); return .{}, false; }

    scene.fish_buffers[1], success = tgpu.createMutable(root, ModelData, fish_count);
    if !success { fish_release(*scene); return .{}, false; }

    floor_value := floor_model_data();
    floor_values: [1] ModelData = .[floor_value];
    scene.floor_buffer, success = tgpu.createMutable(root, floor_values);
    if !success { fish_release(*scene); return .{}, false; }

    scene.camera_position = xyz(CAMERA_INITIAL_POSITION.x, CAMERA_INITIAL_POSITION.y, CAMERA_INITIAL_POSITION.z);
    scene.target = xyz(CAMERA_INITIAL_TARGET.x, CAMERA_INITIAL_TARGET.y, CAMERA_INITIAL_TARGET.z);
    scene.aspect = ifx width > 0 && height > 0 then cast(float) width / cast(float) height else 1.0;
    scene.radius = length(scene.camera_position - scene.target);
    scene.yaw = fmod_cycling(atan2(scene.camera_position.x, scene.camera_position.z) + PI, PI);
    scene.pitch = asin(scene.camera_position.y / scene.radius);
    scene.view = lookAt(scene.camera_position, scene.target, xyz(0.0, 1.0, 0.0));
    scene.projection = perspective(FISH_FIELD_OF_VIEW, scene.aspect, FISH_NEAR, FISH_FAR);
    scene.camera_dirty = true;
    scene.speed_multiplier = 1.0;

    scene.camera, success = tgpu.createUniform(root, Camera, fish_camera_value(*scene),
                                               camera_uniform_record());
    if !success { fish_release(*scene); return .{}, false; }

    line: Line3;
    scene.mouse_ray, success = tgpu.createUniform(root, Line3, line, line3_uniform_record());
    if !success { fish_release(*scene); return .{}, false; }

    scene.time_passed, success = tgpu.createUniform(root, float32, 0.0);
    if !success { fish_release(*scene); return .{}, false; }

    scene.current_time, success = tgpu.createUniform(root, float32, 0.0);
    if !success { fish_release(*scene); return .{}, false; }

    scene.fish_behavior, success = tgpu.createUniform(root, Fish_Behavior, FISH_PRESET_DEFAULT,
                                                      fish_behavior_uniform_record());
    if !success { fish_release(*scene); return .{}, false; }

    scene.seed, success = tgpu.createUniform(root, float32, 0.0);
    if !success { fish_release(*scene); return .{}, false; }

    scene.sampler, success = tgpu.createSampler(root, .{
        mag_filter = .Linear,
        min_filter = .Linear,
        mipmap_filter = .Nearest,
        address_u = .Repeat,
        address_v = .Repeat,
    });
    if !success { fish_release(*scene); return .{}, false; }

    scene.render_layout, success = fish_create_render_layout(root);
    if !success { fish_release(*scene); return .{}, false; }

    scene.compute_layout, success = fish_create_compute_layout(root, fish_count);
    if !success { fish_release(*scene); return .{}, false; }

    for index: 0..1 {
        resources := Fish_Compute_Resources.{
            currentFishData = scene.fish_buffers[index],
            nextFishData = scene.fish_buffers[1 - index],
            mouseRay = scene.mouse_ray,
            timePassed = scene.time_passed,
            fishBehavior = scene.fish_behavior,
        };

        scene.compute_groups[index], success = tgpu.createBindGroup(root, scene.compute_layout, resources);
        if !success { fish_release(*scene); return .{}, false; }
    }

    scene.compute_pipeline, success = tgpu.createComputePipeline(root, FISH_COMPUTE_SOURCE,
                                                                 *scene.compute_layout);
    if !success { fish_release(*scene); return .{}, false; }

    // The two fixed dispatches are prepared once; the pass entry still revalidates them.
    workgroups := cast(u32) ((fish_count + 63) / 64);

    for index: 0..1 {
        scene.dispatches[index], success = tgpu.prepareComputeDispatch(scene.compute_pipeline,
                                                                       scene.compute_groups[index], workgroups);
        if !success { fish_release(*scene); return .{}, false; }
    }

    reset_resources := Fish_Reset_Resources.{
        buffer0 = scene.fish_buffers[0],
        buffer1 = scene.fish_buffers[1],
        seed = scene.seed,
    };

    scene.reset_pipeline, success = tgpu.createGuardedComputePipeline(root, FISH_RESET_SOURCE,
                                                                      "update", *reset_resources);
    if !success { fish_release(*scene); return .{}, false; }

    scene.renderer.format = format;
    scene.renderer.fish_count = fish_count;
    scene.renderer.floor_polygon_count = scene.floor_model.polygon_count;
    scene.renderer.fish_polygon_count = scene.fish_model.polygon_count;

    scene.renderer.pipeline, success = fish_create_render_pipeline(root, *scene.render_layout, format,
                                                                   scene.fish_model.vertex_buffer);
    if !success { fish_release(*scene); return .{}, false; }

    for index: 0..1 {
        resources := Fish_Render_Resources.{
            modelData = scene.fish_buffers[index],
            modelTexture = scene.fish_model.texture,
            camera = scene.camera,
            sampler = scene.sampler,
            currentTime = scene.current_time,
        };

        scene.render_fish_groups[index], success = tgpu.createBindGroup(root, scene.render_layout, resources);
        if !success { fish_release(*scene); return .{}, false; }
    }

    floor_resources := Fish_Render_Resources.{
        modelData = scene.floor_buffer,
        modelTexture = scene.floor_model.texture,
        camera = scene.camera,
        sampler = scene.sampler,
        currentTime = scene.current_time,
    };

    scene.render_floor_group, success = tgpu.createBindGroup(root, scene.render_layout, floor_resources);
    if !success { fish_release(*scene); return .{}, false; }

    if !fish_rebind(root, *scene) { fish_release(*scene); return .{}, false; }

    if width > 0 && height > 0 {
        if !fish_resize(root, *scene, width, height) { fish_release(*scene); return .{}, false; }
    }

    return scene, true;
}

floor_model_data :: () -> ModelData {
    value: ModelData;
    value.position = xyz(0.0, -AQUARIUM_SIZE.y / 2.0 - 1.0, 0.0);
    value.direction = xyz(1.0, 0.0, 0.0);
    value.scale = 1.0;
    value.variant = 0.0;
    value.applySinWave = 0;
    value.applySeaFog = 1;
    value.applySeaDesaturation = 0;
    return value;
}

// Rebuilds the render draw states against the current pipeline and persistent buffers/groups.
fish_rebind :: (root: *tgpu.Root, scene: Fish_Scene) -> bool {
    return fish_bind_render_states(*scene.renderer, scene.floor_model.vertex_buffer,
                                   scene.fish_model.vertex_buffer, scene.render_floor_group,
                                   scene.render_fish_groups);
}

// Writes a fresh seed, switches to the init preset and dispatches the reset. The deadline restores
// the default preset after 300 ms of unscaled time.
fish_reset :: (root: *tgpu.Root, scene: *Fish_Scene, seed: float, now_seconds: float) -> bool {
    if !tgpu.write(root, scene.seed, seed) return false;
    if !tgpu.write(root, scene.fish_behavior, FISH_PRESET_INIT) return false;
    if !tgpu.dispatchThreads(scene.reset_pipeline, cast(u32) scene.fish_count) return false;

    scene.speed_multiplier = 3.0;
    scene.preset_deadline = now_seconds + FISH_INIT_PRESET_SECONDS;
    scene.has_preset_deadline = true;

    return true;
}

// Restores the default preset once the init window has passed.
fish_update_preset :: (root: *tgpu.Root, scene: *Fish_Scene, now_seconds: float) -> bool {
    if !scene.has_preset_deadline || now_seconds < scene.preset_deadline return true;

    scene.has_preset_deadline = false;
    scene.speed_multiplier = 1.0;

    return tgpu.write(root, scene.fish_behavior, FISH_PRESET_DEFAULT);
}

// Fixed-eye target motion: drag deltas in client pixels become yaw and pitch around the fixed eye.
fish_update_camera_target :: (scene: *Fish_Scene, dx, dy, client_width, client_height: float) -> bool {
    if client_width <= 0.0 || client_height <= 0.0 return false;

    scene.yaw += (dx / client_width) * 2.5;
    scene.pitch += (dy / client_height) * 2.5;
    scene.yaw = clamp(scene.yaw, (PI / 4.0) * -0.2, (PI / 4.0) * 2.2);
    scene.pitch = clamp(scene.pitch, -PI / 4.0, PI / 4.0);

    new_x := scene.radius * sin(scene.yaw) * cos(scene.pitch);
    new_y := scene.radius * sin(scene.pitch);
    new_z := scene.radius * cos(scene.yaw) * cos(scene.pitch);
    scene.target = xyz(new_x, new_y, new_z);
    scene.view = lookAt(scene.camera_position, scene.target, xyz(0.0, 1.0, 0.0));
    scene.camera_dirty = true;

    return true;
}

// Maps a client point to the drawable, builds the inverse-transformed world point and returns the
// normalized eye-to-point ray.
fish_mouse_ray :: (scene: *Fish_Scene, client_x, client_y, client_width, client_height: float,
                   drawable_width, drawable_height: s32) -> line: Line3, success: bool {
    if client_width <= 0.0 || client_height <= 0.0 || drawable_width <= 0 || drawable_height <= 0 return .{}, false;

    canvas_x := clamp(cast(s32) floor(client_x * cast(float) drawable_width / client_width), 0, drawable_width - 1);
    canvas_y := clamp(cast(s32) floor(client_y * cast(float) drawable_height / client_height), 0, drawable_height - 1);

    clip := Vector4.{
        (cast(float) canvas_x / cast(float) drawable_width) * 2.0 - 1.0,
        (1.0 - cast(float) canvas_y / cast(float) drawable_height) * 2.0 - 1.0,
        0.0,
        1.0,
    };

    value := fish_camera_value(scene);
    intermediate := inverse(value.projection) * clip;
    world := inverse(value.view) * intermediate;

    if world.w == 0.0 return .{}, false;

    world_point := xyz(world.x / world.w, world.y / world.w, world.z / world.w);
    direction := world_point - scene.camera_position;

    if length(direction) == 0.0 return .{}, false;

    line.origin = scene.camera_position;
    line.dir = normalize(direction);

    return line, true;
}

fish_resize :: (root: *tgpu.Root, scene: *Fish_Scene, width, height: s32) -> bool {
    if width <= 0 || height <= 0 return false;

    aspect := cast(float) width / cast(float) height;

    if aspect != scene.aspect {
        scene.aspect = aspect;
        scene.projection = perspective(FISH_FIELD_OF_VIEW, aspect, FISH_NEAR, FISH_FAR);
        scene.camera_dirty = true;
    }

    return fish_resize_depth(root, *scene.renderer, width, height);
}

// A presentation-format change rebuilds only the colour pipeline and its draw states. Buffers,
// groups, uniforms and depth survive.
fish_rebuild_format :: (root: *tgpu.Root, scene: *Fish_Scene, format: WGPUTextureFormat) -> bool {
    tgpu.release(*scene.renderer.pipeline);

    success: bool;
    scene.renderer.pipeline, success = fish_create_render_pipeline(root, *scene.render_layout, format,
                                                                   scene.fish_model.vertex_buffer);
    if !success return false;

    scene.renderer.format = format;
    return fish_rebind(root, scene.*);
}

// Records the fixed simulation dispatch into an open encoder.
fish_encode_compute :: (encoder: WGPUCommandEncoder, scene: *Fish_Scene, index: s32) -> bool {
    pass_desc: WGPUComputePassDescriptor;
    compute_pass := wgpuCommandEncoderBeginComputePass(encoder, *pass_desc);

    if !compute_pass {
        log_error("3d fish: could not begin the simulation pass");
        return false;
    }

    recorded := tgpu.dispatchToPass(compute_pass, scene.dispatches[index]);
    wgpuComputePassEncoderEnd(compute_pass);
    wgpuComputePassEncoderRelease(compute_pass);

    return recorded;
}

// One simulation step and render on one encoder: one optional compute pass, one render pass, one
// submit. The next parity index is published only after the submission succeeds.
fish_record_step :: (root: *tgpu.Root, scene: *Fish_Scene, colour_view: WGPUTextureView,
                     now_ms, delta_ms: float, simulate: bool) -> bool {
    if !simulate return fish_record_redraw(root, scene, colour_view);

    next_odd := !scene.odd;
    render_index: s32 = ifx next_odd then cast(s32) 1 else cast(s32) 0;

    if !tgpu.write(root, scene.current_time, now_ms) return false;
    if !tgpu.write(root, scene.time_passed, delta_ms * scene.speed_multiplier) return false;
    if !fish_upload_camera(root, scene) return false;

    encoder := wgpuDeviceCreateCommandEncoder(root.device, null);

    if !encoder {
        log_error("3d fish: could not create the frame encoder");
        return false;
    }

    recorded := fish_encode_compute(encoder, scene, render_index);
    if recorded recorded = fish_record_render(encoder, *scene.renderer, colour_view, render_index);

    commands := wgpuCommandEncoderFinish(encoder, null);
    wgpuCommandEncoderRelease(encoder);

    if !commands {
        log_error("3d fish: could not finish the frame encoder");
        return false;
    }

    if !recorded {
        wgpuCommandBufferRelease(commands);
        return false;
    }

    wgpuQueueSubmit(root.queue, 1, *commands);
    wgpuCommandBufferRelease(commands);

    scene.odd = next_odd;
    return true;
}

// Simulation-only submission for the timing mode. No camera or colour target is touched.
fish_record_compute_only :: (root: *tgpu.Root, scene: *Fish_Scene, now_ms, delta_ms: float) -> bool {
    next_odd := !scene.odd;
    render_index: s32 = ifx next_odd then cast(s32) 1 else cast(s32) 0;

    if !tgpu.write(root, scene.current_time, now_ms) return false;
    if !tgpu.write(root, scene.time_passed, delta_ms * scene.speed_multiplier) return false;

    encoder := wgpuDeviceCreateCommandEncoder(root.device, null);

    if !encoder {
        log_error("3d fish: could not create the compute encoder");
        return false;
    }

    recorded := fish_encode_compute(encoder, scene, render_index);
    commands := wgpuCommandEncoderFinish(encoder, null);
    wgpuCommandEncoderRelease(encoder);

    if !commands {
        log_error("3d fish: could not finish the compute encoder");
        return false;
    }

    if !recorded {
        wgpuCommandBufferRelease(commands);
        return false;
    }

    wgpuQueueSubmit(root.queue, 1, *commands);
    wgpuCommandBufferRelease(commands);

    scene.odd = next_odd;
    return true;
}

// Render-only redraw with the last simulated source, for resize and skipped simulation.
fish_record_redraw :: (root: *tgpu.Root, scene: *Fish_Scene, colour_view: WGPUTextureView) -> bool {
    render_index: s32 = ifx scene.odd then cast(s32) 1 else cast(s32) 0;

    encoder := wgpuDeviceCreateCommandEncoder(root.device, null);

    if !encoder {
        log_error("3d fish: could not create the redraw encoder");
        return false;
    }

    recorded := fish_record_render(encoder, *scene.renderer, colour_view, render_index);
    commands := wgpuCommandEncoderFinish(encoder, null);
    wgpuCommandEncoderRelease(encoder);

    if !commands {
        log_error("3d fish: could not finish the redraw encoder");
        return false;
    }

    if !recorded {
        wgpuCommandBufferRelease(commands);
        return false;
    }

    wgpuQueueSubmit(root.queue, 1, *commands);
    wgpuCommandBufferRelease(commands);

    return true;
}

// Ordered pointer state: one active pointer, left/touch drag moves the target, every press, hover
// and drag refreshes the ray. Capture loss ends the drag without starting a later hover drag.
Fish_Input :: struct {
    // The pump's capture state; the frame replay below keeps its own pointer identity.
    drag: support.Pointer_Drag = .{ allowed_buttons = support.POINTER_LEFT };
    events: [..] support.Pointer_Event;
    drag_active: bool;
    drag_source: support.Pointer_Source;
    drag_id: u32;
    drag_previous_x, drag_previous_y: float;
    // The last ray sample is independent of the drag: any press or hover updates it.
    ray_valid: bool;
    ray_pending: bool;
    ray_x, ray_y: float;
    client_width, client_height: float;
    reset_requested: bool;
    quit: bool;
}

// Uploads the last ray sample once for the batch, using the current view and extents. Invalid or
// zero extents are a skipped sample, not a fatal error.
fish_refresh_ray :: (root: *tgpu.Root, scene: *Fish_Scene, input: *Fish_Input,
                     drawable_width, drawable_height: s32) -> bool {
    if !input.ray_valid return true;
    if input.client_width <= 0.0 || input.client_height <= 0.0 ||
       drawable_width <= 0 || drawable_height <= 0 return true;

    line, ok := fish_mouse_ray(scene, input.ray_x, input.ray_y, input.client_width,
                               input.client_height, drawable_width, drawable_height);

    if !ok return true;

    if !tgpu.write(root, scene.mouse_ray, line) return false;

    input.ray_pending = false;
    return true;
}

fish_apply_pointer_events :: (input: *Fish_Input, root: *tgpu.Root, scene: *Fish_Scene,
                              client_width, client_height: float,
                              drawable_width, drawable_height: s32) -> bool {
    input.client_width = client_width;
    input.client_height = client_height;

    for event: input.events {
        if event.kind == .DOWN {
            input.ray_valid = true;
            input.ray_pending = true;
            input.ray_x = event.x;
            input.ray_y = event.y;

            // A second touch cannot take over an active drag.
            if !input.drag_active && (event.source == .TOUCH || event.button == 0) {
                input.drag_active = true;
                input.drag_source = event.source;
                input.drag_id = event.pointer_id;
                input.drag_previous_x = event.x;
                input.drag_previous_y = event.y;
            }
            continue;
        }

        if event.kind == .MOVE {
            input.ray_valid = true;
            input.ray_pending = true;
            input.ray_x = event.x;
            input.ray_y = event.y;

            if input.drag_active && input.drag_source == event.source && input.drag_id == event.pointer_id {
                dx := event.x - input.drag_previous_x;
                dy := event.y - input.drag_previous_y;

                input.drag_previous_x = event.x;
                input.drag_previous_y = event.y;

                if !fish_update_camera_target(scene, dx, dy, client_width, client_height) continue;
            }
            continue;
        }

        if event.kind == .UP {
            if input.drag_active && input.drag_source == event.source && input.drag_id == event.pointer_id &&
               (event.source == .TOUCH || event.button == 0) {
                input.drag_active = false;
            }
            continue;
        }

        if event.kind == .CANCEL || event.kind == .LOST_CAPTURE {
            if input.drag_active && input.drag_source == event.source && input.drag_id == event.pointer_id {
                input.drag_active = false;
            }
        }
    }

    for event: events_this_frame {
        if event.type == .QUIT input.quit = true;
        if event.type == .KEYBOARD && event.key_pressed {
            if event.key_code == .ESCAPE input.quit = true;
            if event.key_code == cast(Key_Code) #char "R" input.reset_requested = true;
        }
    }

    // All camera deltas are replayed first; only the final visible ray is uploaded.
    return fish_refresh_ray(root, scene, input, drawable_width, drawable_height);
}

fish_release :: (scene: *Fish_Scene) {
    tgpu.release(*scene.reset_pipeline);
    tgpu.release(*scene.compute_pipeline);
    fish_release_renderer(*scene.renderer);

    tgpu.release(*scene.render_floor_group);
    tgpu.release(*scene.render_fish_groups[0]);
    tgpu.release(*scene.render_fish_groups[1]);
    tgpu.release(*scene.compute_groups[0]);
    tgpu.release(*scene.compute_groups[1]);

    tgpu.release(*scene.camera);
    tgpu.release(*scene.mouse_ray);
    tgpu.release(*scene.time_passed);
    tgpu.release(*scene.current_time);
    tgpu.release(*scene.fish_behavior);
    tgpu.release(*scene.seed);
    tgpu.release(*scene.sampler);

    tgpu.release(*scene.fish_buffers[0]);
    tgpu.release(*scene.fish_buffers[1]);
    tgpu.release(*scene.floor_buffer);

    tgpu.release(*scene.fish_model.vertex_buffer);
    tgpu.release(*scene.fish_model.texture);
    tgpu.release(*scene.floor_model.vertex_buffer);
    tgpu.release(*scene.floor_model.texture);

    tgpu.release(*scene.render_layout);
    tgpu.release(*scene.compute_layout);

    scene.* = .{};
}
