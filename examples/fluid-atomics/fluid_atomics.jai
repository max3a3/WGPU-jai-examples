// Fluid state, sample seed, scheduler and one combined compute/copy/draw frame.
//
// The grid is fixed for the life of a Fluid. `currentWater` is the snapshot the compute pass
// reads; `nextWater` is the atomic accumulator; after the pass the accumulator is copied into the
// snapshot, restoring equal contents for the next tick.

#import "Basic";
#import "Math";
#import "Window_Type";
#import "Extensions/WebGPU";
support :: #import "Example_Support";
tgpu :: #import "T_WGPU";

#load "shaders.jai";

FLUID_DEFAULT_SIZE :: 32;
FLUID_TIMESTEP_MS :: 25.0;
FLUID_WORKGROUP_SIZE :: 16;
FLUID_WATER_MAX :: 0x00FF_FFFF;
FLUID_SOURCE_RATE :: 20;

CELL_EMPTY :: 0;
CELL_WALL :: 1;
CELL_SOURCE :: 2;
CELL_DRAIN :: 3;

Fluid_Config :: struct {
    width := FLUID_DEFAULT_SIZE;
    height := FLUID_DEFAULT_SIZE;
    viscosity := 1000;
}

// Byte layout matches the reference's `{ resolution: vec2u, viscosity: u32 }` plus one reserved
// word so the uniform record is 16 bytes. The shader reconstructs the resolution from the two
// scalar fields.
SimParams :: struct {
    width: u32;
    height: u32;
    viscosity: u32;
    reserved: u32;
}

#assert size_of(SimParams) == 16;

sim_params_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("SimParams", 16, .[
        tgpu.uniformU32("width", 0),
        tgpu.uniformU32("height", 4),
        tgpu.uniformU32("viscosity", 8),
        tgpu.uniformU32("reserved", 12),
    ]);
}

Fluid :: struct {
    root: tgpu.Root;
    instance: WGPUInstance;
    device: WGPUDevice;
    config: Fluid_Config;

    params: tgpu.Typed_Uniform(SimParams);
    flags: tgpu.Scalar_Storage(u32);
    current_water: tgpu.Scalar_Storage(u32);
    next_water: tgpu.Scalar_Storage(u32);

    layout: tgpu.Shared_Bind_Group_Layout;
    group: tgpu.BindGroup;
    compute_pipeline: tgpu.Compute_Pipeline;
    dispatch: tgpu.Compute_Dispatch;
    display_pipeline: tgpu.Bound_Render_Pipeline;
    draw_state: tgpu.Draw_State;
    format: WGPUTextureFormat;

    canvas: tgpu.Canvas_Context;
    has_canvas: bool;

    ticks: u64;
    copies: u64;
    copied_bytes: u64;
    submissions: u64;
}

Fluid_Frame :: struct {
    fluid: *Fluid;
    simulate: bool;
    width, height: s32;
    // True once the frame's command buffer was submitted, even if presentation then fails.
    submitted: bool;
}

// Startup and resize scheduling. One tick may be pending across skipped acquisitions; at most one
// interval is consumed per advance, even when several elapsed.
Fluid_Scheduler :: struct {
    accumulated_ms: float;
    pending: bool = true;
}

fluid_scheduler_advance :: (scheduler: *Fluid_Scheduler, delta_ms: float) {
    if delta_ms > 0.0 scheduler.accumulated_ms += delta_ms;

    // Elapsed time keeps accruing while a tick waits for a drawable, but only one interval is
    // converted at a time and only when nothing is already pending.
    if !scheduler.pending && scheduler.accumulated_ms >= FLUID_TIMESTEP_MS {
        scheduler.accumulated_ms -= FLUID_TIMESTEP_MS;
        scheduler.pending = true;
    }
}

fluid_scheduler_presented :: (scheduler: *Fluid_Scheduler, drawn: bool) {
    if drawn scheduler.pending = false;
}

fluid_workgroups :: (extent: s64) -> u32 {
    return cast(u32) ((extent + FLUID_WORKGROUP_SIZE - 1) / FLUID_WORKGROUP_SIZE);
}

init_root :: (fluid: *Fluid, instance: WGPUInstance, device: WGPUDevice) -> bool {
    fluid.* = .{};
    fluid.instance = instance;
    fluid.device = device;

    root, root_ok := tgpu.initFromDevice(device);
    if !root_ok return false;
    fluid.root = root;
    return true;
}

attach_canvas :: (fluid: *Fluid, window: Window_Type, surface: WGPUSurface,
                  adapter: WGPUAdapter) -> bool {
    canvas, canvas_ok := tgpu.configureContext(*fluid.root, .{
        window = window,
        surface = surface,
        adapter = adapter,
        alpha_mode = .Premultiplied,
    });
    if !canvas_ok return false;

    fluid.canvas = canvas;
    fluid.has_canvas = true;
    return true;
}

init_resources :: (fluid: *Fluid, config: Fluid_Config,
                   color_format: WGPUTextureFormat) -> bool {
    if config.width <= 0 || config.height <= 0 ||
       config.width > 0xFFFF_FFFF || config.height > 0xFFFF_FFFF {
        log_error("fluid-atomics: the grid needs dimensions in 1..u32 max, got % x %",
                  config.width, config.height);
        return false;
    }

    if config.viscosity < 0 || config.viscosity > 0xFFFF_FFFF {
        log_error("fluid-atomics: viscosity % does not fit u32", config.viscosity);
        return false;
    }

    cell_count := cast(u64) config.width * cast(u64) config.height;

    if cell_count == 0 || cell_count > 0xFFFF_FFFF {
        log_error("fluid-atomics: the grid size overflows a u32 element count");
        return false;
    }

    limits: WGPULimits;
    if wgpuDeviceGetLimits(fluid.device, *limits) != .Success {
        log_error("fluid-atomics: could not query device limits");
        return false;
    }

    if limits.maxComputeWorkgroupSizeX < FLUID_WORKGROUP_SIZE ||
       limits.maxComputeWorkgroupSizeY < FLUID_WORKGROUP_SIZE ||
       limits.maxComputeInvocationsPerWorkgroup < FLUID_WORKGROUP_SIZE * FLUID_WORKGROUP_SIZE {
        log_error("fluid-atomics: the device cannot run a % x % workgroup",
                  FLUID_WORKGROUP_SIZE, FLUID_WORKGROUP_SIZE);
        return false;
    }

    byte_size := cell_count * 4;

    if byte_size > limits.maxStorageBufferBindingSize || byte_size > limits.maxBufferSize {
        log_error("fluid-atomics: the % x % grid needs % bytes, above the device limit",
                  config.width, config.height, byte_size);
        return false;
    }

    if fluid_workgroups(config.width) > limits.maxComputeWorkgroupsPerDimension ||
       fluid_workgroups(config.height) > limits.maxComputeWorkgroupsPerDimension {
        log_error("fluid-atomics: the % x % dispatch exceeds the workgroup limit",
                  config.width, config.height);
        return false;
    }

    fluid.config = config;

    ok: bool;
    fluid.flags, ok = tgpu.createScalarStorage(*fluid.root, u32, cast(s64) cell_count);
    if !ok return false;

    fluid.current_water, ok = tgpu.createScalarStorage(*fluid.root, u32, cast(s64) cell_count);
    if !ok return false;

    fluid.next_water, ok = tgpu.createScalarStorage(*fluid.root, u32, cast(s64) cell_count);
    if !ok return false;

    fluid.params, ok = tgpu.createUniform(*fluid.root, SimParams,
                                          sim_params(config), sim_params_record());
    if !ok return false;

    fluid.layout, ok = tgpu.bindGroupLayout(*fluid.root, tgpu.Uniform_Binding.[
        tgpu.storageBufferBinding("flags", u32, cast(s64) cell_count, .READ_ONLY,
                                  .Compute | .Fragment),
        tgpu.storageBufferBinding("currentWater", u32, cast(s64) cell_count, .READ_ONLY,
                                  .Compute | .Fragment),
        tgpu.atomicU32StorageBinding("nextWater", cast(s64) cell_count),
        tgpu.uniformBinding("simParams", SimParams, sim_params_record(),
                            .Compute | .Fragment),
    ]);
    if !ok return false;

    fluid.group, ok = tgpu.createBindGroup(*fluid.root, fluid.layout, .[
        tgpu.namedStorageEntry("flags", fluid.flags),
        tgpu.namedStorageEntry("currentWater", fluid.current_water),
        tgpu.namedStorageEntry("nextWater", fluid.next_water),
        tgpu.namedEntry("simParams", fluid.params),
    ]);
    if !ok return false;

    wgpuDevicePushErrorScope(fluid.device, .Validation);
    fluid.compute_pipeline, ok = tgpu.createComputePipeline(*fluid.root, FLUID_COMPUTE_WGSL,
                                                            *fluid.layout, "main");
    error_type, message := webgpu_pop_error_scope(fluid.instance, fluid.device);

    if !ok || error_type != .NoError {
        log_error("fluid-atomics: compute pipeline creation failed: % %", error_type, message);
        return false;
    }

    fluid.dispatch, ok = tgpu.prepareComputeDispatch(fluid.compute_pipeline, fluid.group,
                                                     fluid_workgroups(config.width),
                                                     fluid_workgroups(config.height), 1);
    if !ok return false;

    if !fluid_create_display(fluid, color_format) return false;
    return true;
}

// Creates and validates one display pipeline plus its prepared draw state. Nothing is published;
// the caller swaps the pair in only after a clean scope.
create_display_pair :: (fluid: *Fluid, color_format: WGPUTextureFormat) ->
        pipeline: tgpu.Bound_Render_Pipeline, state: tgpu.Draw_State, success: bool {
    wgpuDevicePushErrorScope(fluid.device, .Validation);
    candidate, pipeline_ok := tgpu.createRenderPipeline(*fluid.root, .{
        vertex = tgpu.fullScreenTriangle(),
        fragment = tgpu.fragmentFn(FLUID_DISPLAY_WGSL, "main"),
        targets = .{ format = color_format },
        shared_layout = *fluid.layout,
    });
    error_type, message := webgpu_pop_error_scope(fluid.instance, fluid.device);

    if !pipeline_ok || error_type != .NoError {
        log_error("fluid-atomics: display pipeline creation failed: % %", error_type, message);
        if pipeline_ok tgpu.release(*candidate);
        return .{}, .{}, false;
    }

    prepared := tgpu.withBindGroup(tgpu.Draw_State.{ pipeline = candidate }, 0, fluid.group);

    if !prepared.pipeline.pipeline {
        tgpu.release(*candidate);
        return .{}, .{}, false;
    }

    return candidate, prepared, true;
}

fluid_create_display :: (fluid: *Fluid, color_format: WGPUTextureFormat) -> bool {
    pipeline, state, created := create_display_pair(fluid, color_format);
    if !created return false;

    fluid.display_pipeline = pipeline;
    fluid.draw_state = state;
    fluid.format = color_format;
    return true;
}

sim_params :: (config: Fluid_Config) -> SimParams {
    return .{ width = cast(u32) config.width, height = cast(u32) config.height,
              viscosity = cast(u32) config.viscosity, reserved = 0 };
}

// Applies the reference's startup brush strokes to a zero-filled grid, in source order.
fluid_seed_sample :: (fluid: *Fluid) -> bool {
    if fluid.config.width != FLUID_DEFAULT_SIZE || fluid.config.height != FLUID_DEFAULT_SIZE {
        log_error("fluid-atomics: the sample scene needs the default % x % grid",
                  FLUID_DEFAULT_SIZE, FLUID_DEFAULT_SIZE);
        return false;
    }

    flags: [FLUID_DEFAULT_SIZE * FLUID_DEFAULT_SIZE] u32;

    middle: s32 = FLUID_DEFAULT_SIZE / 2;
    radius: s32 = FLUID_DEFAULT_SIZE / 8;
    stamp_disk(*flags, middle, middle, radius, CELL_WALL);

    source_y: s32 = middle + FLUID_DEFAULT_SIZE / 4;
    source_radius: s32 = min(radius / 8, 6);
    stamp_disk(*flags, middle, source_y, source_radius, CELL_SOURCE);

    stamp_line(*flags, 0, 0, FLUID_DEFAULT_SIZE - 1, 0, CELL_WALL);

    side_wall_top: s32 = FLUID_DEFAULT_SIZE / 8 - 1;
    if side_wall_top >= 0 {
        stamp_line(*flags, 0, 0, 0, side_wall_top, CELL_WALL);
        stamp_line(*flags, FLUID_DEFAULT_SIZE - 1, 0, FLUID_DEFAULT_SIZE - 1, side_wall_top,
                   CELL_WALL);
    }

    // The two water arrays are fresh zero-initialized storage; the seed only writes flags.
    return tgpu.write(*fluid.root, fluid.flags, flags);
}

// Stamps cells whose integer center lies within `radius` of (cx, cy), matching the brush test.
stamp_disk :: (flags: *[FLUID_DEFAULT_SIZE * FLUID_DEFAULT_SIZE] u32, cx, cy, radius: s32,
               kind: u32) {
    radius_squared := radius * radius;

    for y: 0..FLUID_DEFAULT_SIZE - 1 {
        for x: 0..FLUID_DEFAULT_SIZE - 1 {
            dx := x - cx;
            dy := y - cy;
            if dx * dx + dy * dy > radius_squared continue;
            flags.*[y * FLUID_DEFAULT_SIZE + x] = kind;
        }
    }
}

// Stamps cells within half a unit of the axis-aligned segment, matching a radius 0.5 line brush.
stamp_line :: (flags: *[FLUID_DEFAULT_SIZE * FLUID_DEFAULT_SIZE] u32,
               x0, y0, x1, y1: s32, kind: u32) {
    min_x := min(x0, x1);
    max_x := max(x0, x1);
    min_y := min(y0, y1);
    max_y := max(y0, y1);

    for y: max(0, min_y - 1)..min(FLUID_DEFAULT_SIZE - 1, max_y + 1) {
        for x: max(0, min_x - 1)..min(FLUID_DEFAULT_SIZE - 1, max_x + 1) {
            dx := cast(float) (x - x0);
            dy := cast(float) (y - y0);
            if x0 == x1 {
                if abs(dx) <= 0.5 && y >= min_y && y <= max_y flags.*[y * FLUID_DEFAULT_SIZE + x] = kind;
            } else {
                if abs(dy) <= 0.5 && x >= min_x && x <= max_x flags.*[y * FLUID_DEFAULT_SIZE + x] = kind;
            }
        }
    }
}

// Records one frame: an optional compute pass, the accumulator-to-snapshot copy, then a clear and
// one full-screen draw. Counters advance only after the single submission succeeds.
fluid_record_frame :: (fluid: *Fluid, view: WGPUTextureView, width, height: s32,
                       simulate: bool) -> bool {
    if !fluid.root.device || !view || width <= 0 || height <= 0 {
        log_error("fluid-atomics: the frame needs a live scene, view and positive size");
        return false;
    }

    state := tgpu.withCenteredViewport(fluid.draw_state, cast(float32) width,
                                       cast(float32) height,
                                       cast(float32) min(width, height),
                                       cast(float32) min(width, height));

    if !state.pipeline.pipeline {
        log_error("fluid-atomics: could not center the fluid viewport");
        return false;
    }

    encoder := wgpuDeviceCreateCommandEncoder(fluid.device, null);
    if !encoder {
        log_error("fluid-atomics: could not create the frame encoder");
        return false;
    }

    recorded := true;

    if simulate {
        pass_desc: WGPUComputePassDescriptor;
        pass := wgpuCommandEncoderBeginComputePass(encoder, *pass_desc);

        if !pass {
            recorded = false;
        } else {
            recorded = tgpu.dispatchToPass(pass, fluid.dispatch);
            wgpuComputePassEncoderEnd(pass);
            wgpuComputePassEncoderRelease(pass);
        }

        if recorded {
            wgpuCommandEncoderCopyBufferToBuffer(encoder,
                                                 fluid.next_water.buffer.native_buffer, 0,
                                                 fluid.current_water.buffer.native_buffer, 0,
                                                 fluid.current_water.buffer.byte_size);
        }
    }

    if recorded {
        attachment: WGPURenderPassColorAttachment;
        attachment.view = view;
        attachment.loadOp = .Clear;
        attachment.storeOp = .Store;
        attachment.clearValue = .{ r = 1.0, g = 1.0, b = 1.0, a = 1.0 };

        pass_desc: WGPURenderPassDescriptor;
        pass_desc.colorAttachmentCount = 1;
        pass_desc.colorAttachments = *attachment;

        pass := wgpuCommandEncoderBeginRenderPass(encoder, *pass_desc);

        if !pass {
            recorded = false;
        } else {
            recorded = tgpu.drawToPass(pass, state, 3);
            wgpuRenderPassEncoderEnd(pass);
            wgpuRenderPassEncoderRelease(pass);
        }
    }

    commands := wgpuCommandEncoderFinish(encoder, null);
    wgpuCommandEncoderRelease(encoder);

    if !commands {
        log_error("fluid-atomics: could not finish the frame encoder");
        return false;
    }

    if !recorded {
        wgpuCommandBufferRelease(commands);
        return false;
    }

    wgpuQueueSubmit(fluid.root.queue, 1, *commands);
    wgpuCommandBufferRelease(commands);
    fluid.submissions += 1;

    if simulate {
        fluid.ticks += 1;
        fluid.copies += 1;
        fluid.copied_bytes += fluid.current_water.buffer.byte_size;
    }

    return true;
}

// Canvas callback: `userdata` is a Fluid_Frame.
fluid_canvas_submit :: (view: WGPUTextureView, userdata: *void) -> bool {
    frame := cast(*Fluid_Frame) userdata;
    submitted := fluid_record_frame(frame.fluid, view, frame.width, frame.height, frame.simulate);
    frame.submitted = submitted;
    return submitted;
}

// A surface-format change replaces only the display pipeline and draw state. A rejected candidate
// leaves the live pair, format and canvas acknowledgement untouched.
fluid_rebuild_format :: (fluid: *Fluid, color_format: WGPUTextureFormat) -> bool {
    pipeline, state, created := create_display_pair(fluid, color_format);
    if !created return false;

    tgpu.release(*fluid.display_pipeline);
    fluid.display_pipeline = pipeline;
    fluid.draw_state = state;
    fluid.format = color_format;

    if fluid.has_canvas tgpu.contextRebuildComplete(*fluid.canvas);
    return true;
}

deinit :: (fluid: *Fluid) {
    if fluid.has_canvas {
        tgpu.release(*fluid.canvas);
        fluid.has_canvas = false;
    }

    tgpu.destroy(*fluid.root);
    fluid.* = .{};
}
