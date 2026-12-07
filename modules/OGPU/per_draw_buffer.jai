// Engine per-draw uniform buffer: camera slots per pass, object slots per mesh, one time slot.
//
// The CPU mirror is the staging memory. Writes mark slots dirty and `flush` uploads one span (or
// per-run spans when mostly clean) before the submit. Slots are handed out once, reused only after
// a reset, and object blocks are rewritten only when the world matrix version or needed fields
// change.

CAMERA_SIZE :: ENGINE_BLOCK_SIZE;
OBJECT_SIZE :: ENGINE_BLOCK_SIZE;
TIME_BINDING_SIZE :: 16;

// Float offsets inside the engine blocks (engine.wgsl).
CAMERA_PROJECTION_FLOAT :: 0;
CAMERA_VIEW_FLOAT :: 16;
CAMERA_POSITION_FLOAT :: 32;
CAMERA_QUATERNION_FLOAT :: 36;
CAMERA_VIEWPORT_FLOAT :: 40;
OBJECT_MODEL_FLOAT :: 0;
OBJECT_NORMAL_FLOAT :: 16;
OBJECT_INVERSE_FLOAT :: 28;

FULL_SPAN_RATIO :: 4;
DEFAULT_PER_DRAW_SIZE :: 64 * 1024;

Per_Draw_Buffer_Options :: struct {
    label := "ogpu per-draw uniforms";
    size: u64 = DEFAULT_PER_DRAW_SIZE;
}

// A mesh's permanent object slot. Caller-owned (later embedded in Mesh) so its address is stable.
Per_Draw_Slot :: struct {
    owner: *Per_Draw_Buffer;
    index: s64 = -1;
    world_version: u64;
    needs: u32;
    submit: u64;
}

Per_Draw_Buffer :: struct {
    gpu: GPU_Context;
    label: string;
    buffer: WGPUBuffer;
    align: u64;
    stride: u64;
    capacity: s64;
    max_capacity: s64;
    size: u64;
    mirror: [..] u8;
    dirty: [..] u8;
    dirty_count: s64;
    dirty_lo: s64;
    dirty_hi: s64;
    next: s64;
    free: [..] s64;
    released: [..] s64;
    camera_slots: [..] s64;
    camera_index: s64;
    time_offset: u64;
    buffer_version: u64;
    submit_index: u64;
    retired: [..] WGPUBuffer;
    upload_calls: u64;
    uploaded_bytes: u64;
    rewrite_warned: bool;
    alive: bool;
}

// Queries the device's uniform-offset alignment, sizes the slot stride and allocates the buffer.
// Time takes slot 0; camera and object slots follow.
init_per_draw_buffer :: (per_draw: *Per_Draw_Buffer, gpu: *GPU_Context,
                         options := Per_Draw_Buffer_Options.{}) -> bool {
    if !per_draw || !gpu_context_live(gpu) return false;
    if per_draw.alive {
        log_error("OGPU: per-draw buffer is already initialized");
        return false;
    }

    limits: WGPULimits;

    if wgpuDeviceGetLimits(gpu.device, *limits) != .Success {
        log_error("OGPU: could not query device limits for the per-draw buffer");
        return false;
    }

    alignment := cast(u64) limits.minUniformBufferOffsetAlignment;
    if alignment == 0 alignment = 256;
    stride := per_draw_align_up(max(cast(u64) CAMERA_SIZE, cast(u64) OBJECT_SIZE), alignment);
    capacity := max(cast(u64) 1, options.size / stride);
    // Dynamic uniform offsets are u32 even on devices with a larger buffer limit.
    max_capacity := min(limits.maxBufferSize / stride, 0xFFFF_FFFF / stride + 1);
    if capacity > max_capacity {
        log_error("OGPU: requested per-draw size % exceeds the % byte limit", options.size,
                  max_capacity * stride);
        return false;
    }

    per_draw.gpu = gpu.*;
    per_draw.label = options.label;
    per_draw.align = alignment;
    per_draw.stride = stride;
    per_draw.capacity = cast(s64) capacity;
    per_draw.max_capacity = cast(s64) max_capacity;
    per_draw.size = cast(u64) per_draw.capacity * per_draw.stride;
    per_draw.buffer = per_draw_create_buffer(per_draw, per_draw.size);

    if !per_draw.buffer {
        per_draw.* = .{};
        return false;
    }

    array_resize(*per_draw.mirror, cast(s64) per_draw.size, initialize = true);
    array_resize(*per_draw.dirty, per_draw.capacity, initialize = true);

    time_index, acquired := per_draw_acquire(per_draw);

    if !acquired {
        destroy_per_draw_buffer(per_draw);
        return false;
    }

    per_draw.time_offset = cast(u64) time_index * per_draw.stride;
    per_draw.alive = true;

    return true;
}

destroy_per_draw_buffer :: (per_draw: *Per_Draw_Buffer) {
    if !per_draw return;

    if per_draw.buffer wgpuBufferRelease(per_draw.buffer);

    for buffer: per_draw.retired if buffer wgpuBufferRelease(buffer);
    array_free(per_draw.retired);
    array_free(per_draw.free);
    array_free(per_draw.released);
    array_free(per_draw.camera_slots);
    array_free(per_draw.dirty);
    array_free(per_draw.mirror);

    per_draw.* = .{};
}

// Writes this pass's camera block and returns its dynamic offset. A null camera writes identity
// projection/view. Each call takes the frame's next camera slot.
write_camera :: (per_draw: *Per_Draw_Buffer, camera: *Camera, width, height: s32) -> offset: u64, success: bool {
    if !per_draw.alive return 0, false;

    slot: s64;

    if per_draw.camera_index < per_draw.camera_slots.count {
        slot = per_draw.camera_slots[per_draw.camera_index];
    } else {
        acquired: bool;
        slot, acquired = per_draw_acquire(per_draw);
        if !acquired return 0, false;
        array_add(*per_draw.camera_slots, slot);
    }

    per_draw.camera_index += 1;

    offset = cast(u64) slot * per_draw.stride;
    base := cast(s64) (offset >> 2);
    f := per_draw_floats(per_draw);

    for index: 0..CAMERA_SIZE / 4 - 1 f[base + index] = 0.0;

    if camera {
        memcpy(f + base + CAMERA_PROJECTION_FLOAT, *camera.projection_matrix, 64);
        memcpy(f + base + CAMERA_VIEW_FLOAT, *camera.view_matrix, 64);
        f[base + CAMERA_POSITION_FLOAT + 0] = camera.world_position.x;
        f[base + CAMERA_POSITION_FLOAT + 1] = camera.world_position.y;
        f[base + CAMERA_POSITION_FLOAT + 2] = camera.world_position.z;
        f[base + CAMERA_QUATERNION_FLOAT + 0] = camera.world_quaternion.x;
        f[base + CAMERA_QUATERNION_FLOAT + 1] = camera.world_quaternion.y;
        f[base + CAMERA_QUATERNION_FLOAT + 2] = camera.world_quaternion.z;
        f[base + CAMERA_QUATERNION_FLOAT + 3] = camera.world_quaternion.w;
    } else {
        identity := wm.IDENTITY;
        memcpy(f + base + CAMERA_PROJECTION_FLOAT, *identity, 64);
        memcpy(f + base + CAMERA_VIEW_FLOAT, *identity, 64);
        f[base + CAMERA_QUATERNION_FLOAT + 3] = 1.0;
    }

    f[base + CAMERA_VIEWPORT_FLOAT + 0] = cast(float) width;
    f[base + CAMERA_VIEWPORT_FLOAT + 1] = cast(float) height;

    per_draw_mark(per_draw, slot);

    return offset, true;
}

// Writes `slot`'s object block and returns its dynamic offset. A static mesh whose world version
// and required fields did not change performs no write and costs no upload.
write_object :: (per_draw: *Per_Draw_Buffer, slot: *Per_Draw_Slot, world: Mat4,
                 world_version: u64, needs: u32) -> offset: u64, success: bool {
    if !per_draw.alive || !slot return 0, false;

    if slot.owner != per_draw {
        if slot.owner release(slot);

        index, acquired := per_draw_acquire(per_draw);

        if !acquired return 0, false;

        slot.owner = per_draw;
        slot.index = index;
        slot.world_version = ~cast(u64) 0;
        slot.needs = 0;
        slot.submit = ~cast(u64) 0;
    }

    moved := slot.world_version != world_version;
    missing := needs & ~slot.needs;

    if !moved && missing == 0 return cast(u64) slot.index * per_draw.stride, true;

    if moved && slot.submit == per_draw.submit_index && !per_draw.rewrite_warned {
        per_draw.rewrite_warned = true;
        print("OGPU: a mesh moved between two passes of one submit; both passes see the last transform\n");
    }

    keep: u32;
    if !moved keep = slot.needs;

    base := cast(s64) (cast(u64) slot.index * (per_draw.stride >> 2));
    f := per_draw_floats(per_draw);
    memcpy(f + base + OBJECT_MODEL_FLOAT, *world, 64);

    if (needs & SHADER_NEEDS_NORMAL) != 0 && (moved || (missing & SHADER_NEEDS_NORMAL) != 0) {
        normal := mat3_world_normal(world);
        memcpy(f + base + OBJECT_NORMAL_FLOAT, *normal, 48);
    }

    if (needs & SHADER_NEEDS_OBJECT) != 0 && (moved || (missing & SHADER_NEEDS_OBJECT) != 0) {
        inverse := wm.inverse(world);
        memcpy(f + base + OBJECT_INVERSE_FLOAT, *inverse, 64);
    }

    slot.world_version = world_version;
    slot.needs = keep | needs;
    slot.submit = per_draw.submit_index;
    per_draw_mark(per_draw, slot.index);

    return cast(u64) slot.index * per_draw.stride, true;
}

// Writes the time block when either value changed. Further calls in one frame upload nothing.
write_time :: (per_draw: *Per_Draw_Buffer, seconds, delta: float) {
    if !per_draw.alive return;

    base := cast(s64) (per_draw.time_offset >> 2);
    f := per_draw_floats(per_draw);

    if f[base] == seconds && f[base + 1] == delta return;

    f[base] = seconds;
    f[base + 1] = delta;
    per_draw_mark(per_draw, cast(s64) (per_draw.time_offset / per_draw.stride));
}

// Returns an object slot. A released slot becomes reusable only after the next reset.
release :: (slot: *Per_Draw_Slot) {
    if !slot.owner return;

    owner := slot.owner;

    if slot.index >= 0 array_add(*owner.released, slot.index);

    slot.owner = null;
    slot.index = -1;
    slot.world_version = 0;
    slot.needs = 0;
    slot.submit = 0;
}

// Uploads dirty slots before the submit: one span when compact, per-run otherwise.
flush :: (per_draw: *Per_Draw_Buffer) {
    if !per_draw.alive || per_draw.dirty_count == 0 return;

    lo := per_draw.dirty_lo;
    hi := per_draw.dirty_hi;

    if hi - lo + 1 <= per_draw.dirty_count * FULL_SPAN_RATIO {
        per_draw_upload(per_draw, lo, hi - lo + 1);
        for index: lo..hi per_draw.dirty[index] = 0;
    } else {
        start: s64 = -1;

        for index: lo..hi + 1 {
            if index <= hi && per_draw.dirty[index] != 0 {
                per_draw.dirty[index] = 0;
                if start < 0 start = index;
            } else if start >= 0 {
                per_draw_upload(per_draw, start, index - start);
                start = -1;
            }
        }
    }

    per_draw.dirty_count = 0;
    per_draw.dirty_lo = 0;
    per_draw.dirty_hi = -1;
}

// Frame boundary: camera slots restart, released slots become reusable, retired buffers go.
reset :: (per_draw: *Per_Draw_Buffer) {
    if !per_draw.alive return;

    per_draw.camera_index = 0;

    for slot: per_draw.released array_add(*per_draw.free, slot);
    array_resize(*per_draw.released, 0);

    per_draw.submit_index += 1;

    for buffer: per_draw.retired if buffer wgpuBufferRelease(buffer);
    array_resize(*per_draw.retired, 0);
}

#scope_module

per_draw_mark :: (per_draw: *Per_Draw_Buffer, slot: s64) {
    if slot < 0 || slot >= per_draw.capacity return;
    if per_draw.dirty[slot] != 0 return;

    per_draw.dirty[slot] = 1;
    per_draw.dirty_count += 1;
    if slot < per_draw.dirty_lo per_draw.dirty_lo = slot;
    if slot > per_draw.dirty_hi per_draw.dirty_hi = slot;
}

#scope_file

per_draw_floats :: (per_draw: *Per_Draw_Buffer) -> *float {
    return cast(*float) per_draw.mirror.data;
}

per_draw_align_up :: (value, alignment: u64) -> u64 {
    return (value + alignment - 1) / alignment * alignment;
}

per_draw_acquire :: (per_draw: *Per_Draw_Buffer) -> index: s64, success: bool {
    if per_draw.free.count > 0 {
        index = per_draw.free[per_draw.free.count - 1];
        array_resize(*per_draw.free, per_draw.free.count - 1);
        return index, true;
    }

    if per_draw.next == per_draw.capacity {
        if !per_draw_grow(per_draw, per_draw.capacity * 2) return -1, false;
    }

    index = per_draw.next;
    per_draw.next += 1;

    return index, true;
}

per_draw_upload :: (per_draw: *Per_Draw_Buffer, first_slot, slot_count: s64) {
    offset := cast(u64) first_slot * per_draw.stride;
    byte_count := cast(u64) slot_count * per_draw.stride;

    wgpuQueueWriteBuffer(per_draw.gpu.queue, per_draw.buffer, offset,
                         per_draw.mirror.data + cast(s64) offset, byte_count);

    per_draw.upload_calls += 1;
    per_draw.uploaded_bytes += byte_count;
}
