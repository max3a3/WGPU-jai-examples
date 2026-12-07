// GPU skinning, ported from ogpu Skin.js: a bind-pose rig, a bone matrix palette and one compute
// pass that writes skinned position/normal storage buffers the render shader reads.
//
// The skin owns its transform nodes, storage buffers and compute kernel; decoded arrays and the
// caller's animations are borrowed. `skin_update` records the compute pass into a caller encoder so
// it shares the render submission; `skin_commit` confirms the frame actually reached the queue.

Skin_Bone :: struct {
    name: string;
    parent: s32;
}

Skin_Ancestor :: struct {
    name: string;
    position: Vec3;
    quaternion: Quat;
    scale: Vec3;
}

// Decoded rig input. Every slice is borrowed for initialization only; labels are copied.
Skin_Data :: struct {
    position: [] float;   // 3 per vertex
    normal: [] float;     // 3 per vertex
    weight: [] float;     // 4 per vertex
    bone_index: [] u32;   // 4 per vertex
    bones: [..] Skin_Bone;
    bind_position: [] float;   // 3 per bone
    bind_quaternion: [] float; // 4 per bone
    bind_scale: [] float;      // 3 per bone
    inverse_bind: [..] float;  // optional, 16 per bone; empty derives them
    ancestors: [..] Skin_Ancestor;
}

// Field names match skin.wgsl's bindings.
Skin_Resources :: struct {
    positionBuffer: Storage_Buffer;
    normalBuffer: Storage_Buffer;
    weightBuffer: Storage_Buffer;
    boneIndexBuffer: Storage_Buffer;
    boneMatrixBuffer: Storage_Buffer;
    positionOutBuffer: Storage_Buffer;
    normalOutBuffer: Storage_Buffer;
}

Skin_Options :: struct {
    label := "skin";
    data: *Skin_Data;
    code: string; // the stand-alone skin.wgsl source
    cache: *Layout_Cache;
}

Skin_Pose_Status :: enum {
    UNCHANGED;
    UPLOADED;
    FAILED;
}

Skin :: struct {
    label: string;
    gpu: *GPU_Context;
    device: WGPUDevice;
    root: Transform;
    ancestors: [..] *Transform;
    bones: [..] *Transform;
    // Upstream pose order: ancestor nodes first, then bones.
    pose_transforms: [..] *Transform;
    inverse_bind: [..] Mat4;
    bone_matrices: [..] float; // 16 per bone, the CPU mirror of the last queued palette
    palette_upload: [..] float; // 16 per bone, scratch for the next upload
    bone_matrix_buffer: Storage_Buffer;
    position: Storage_Buffer;
    normal: Storage_Buffer;
    weight: Storage_Buffer;
    bone_index: Storage_Buffer;
    skinned_position: Storage_Buffer;
    skinned_normal: Storage_Buffer;
    kernel: Compute_Kernel;
    animations: [..] *Animation;
    vertex_count: u32;
    workgroups: u32;
    // Skinned outputs do not match the queued palette yet.
    pose_dirty := true;
    // One recorded, unsubmitted pose may be outstanding per skin.
    pending_recording: bool;
    pending_pose: u64;
    pose_version: u64;
    palette_uploads: u64;
    dispatches: u64;
    alive: bool;
}

init_skin :: (skin: *Skin, gpu: *GPU_Context, options: Skin_Options) -> bool {
    if !skin || !gpu_context_live(gpu) return false;

    if skin.alive {
        log_error("OGPU: skin '%' is already initialized", skin.label);
        return false;
    }

    if !options.data || !skin_validate(options.data) return false;
    if !options.code.count || !options.cache || options.cache.device != gpu.device {
        log_error("OGPU: a skin needs its compute source and a layout cache for this device");
        return false;
    }

    skin.* = .{};
    skin.gpu = gpu;
    skin.device = gpu.device;
    skin.label = copy_string(options.label);
    init_transform(*skin.root);
    skin.root.label = copy_string(options.label);
    data := options.data;
    success: bool;
    defer { if !success destroy_skin(skin); }

    if !skin_build_nodes(skin, data) return false;

    if !skin_build_inverse_bind(skin, data) return false;

    vertex_count := data.position.count / 3;
    skin.vertex_count = cast(u32) vertex_count;
    skin.workgroups = cast(u32) ((vertex_count + SKIN_WORKGROUP_SIZE - 1) / SKIN_WORKGROUP_SIZE);

    if !skin_build_buffers(skin, gpu, data) return false;

    if !init_compute_kernel(*skin.kernel, gpu, .{
        label = tprint("%-skinner", options.label),
        code = options.code,
        entry = "skin",
        cache = options.cache,
    }, Skin_Resources.{
        positionBuffer = skin.position,
        normalBuffer = skin.normal,
        weightBuffer = skin.weight,
        boneIndexBuffer = skin.bone_index,
        boneMatrixBuffer = skin.bone_matrix_buffer,
        positionOutBuffer = skin.skinned_position,
        normalOutBuffer = skin.skinned_normal,
    }) return false;

    skin.alive = true;
    success = true;

    return true;
}

// Releases the kernel and its group, every storage buffer and every owned node. Animations are
// caller-owned and only unregistered.
destroy_skin :: (skin: *Skin) {
    if !skin return;

    destroy_compute_kernel(*skin.kernel);
    destroy_storage_buffer(*skin.skinned_normal);
    destroy_storage_buffer(*skin.skinned_position);
    destroy_storage_buffer(*skin.bone_matrix_buffer);
    destroy_storage_buffer(*skin.bone_index);
    destroy_storage_buffer(*skin.weight);
    destroy_storage_buffer(*skin.normal);
    destroy_storage_buffer(*skin.position);

    for bone: skin.bones destroy_transform(bone);
    for ancestor: skin.ancestors destroy_transform(ancestor);
    array_free(skin.bones);
    array_free(skin.ancestors);
    array_free(skin.pose_transforms);
    array_free(skin.inverse_bind);
    array_free(skin.bone_matrices);
    array_free(skin.palette_upload);
    array_free(skin.animations);
    deinit_transform(*skin.root);
    if skin.label.count free(skin.label);

    skin.* = .{};
}

skin_add_animation :: (skin: *Skin, animation: *Animation) {
    if !skin.alive || !animation || !animation.alive return;

    for existing, index: skin.animations {
        if existing.label == animation.label {
            skin.animations[index] = animation;
            return;
        }
    }

    array_add(*skin.animations, animation);
}

skin_get_animation :: (skin: *Skin, label: string) -> *Animation {
    for animation: skin.animations {
        if animation.label == label return animation;
    }

    return null;
}

// Blends every registered clip in insertion order; the first forces its pose. A failed sample stops
// the blend before any bone upload so a bad clip cannot dispatch a partial pose.
skin_apply_animations :: (skin: *Skin) -> bool {
    total_weight: float;
    index: s64;

    for animation: skin.animations {
        if !animation.alive {
            log_error("OGPU: skin '%' has a released animation registered", skin.label);
            return false;
        }
        total_weight += animation.weight;
        if !animation_update(animation, total_weight, index == 0) return false;
        index += 1;
    }

    return true;
}

// Recomputes root-relative skin matrices and queues changed ones. The CPU mirror only moves after a
// successful upload, so a failed write leaves the last queued palette in place and the identical
// pose retries. Refuses while another pose is recorded but not yet committed.
skin_update_bones :: (skin: *Skin) -> Skin_Pose_Status {
    if !skin.alive return .FAILED;

    if skin.pending_recording {
        log_error("OGPU: skin '%' has a recorded pose; commit or abandon it first", skin.label);
        return .FAILED;
    }

    update_matrix_world(*skin.root, true);
    root_inverse := wm.inverse(skin.root.world_matrix);
    changed := false;

    for bone, index: skin.bones {
        matrix := wm.multiply(wm.multiply(root_inverse, bone.world_matrix), skin.inverse_bind[index]);
        offset := index * 16;

        for component: 0..15 {
            value := matrix.values[component];
            skin.palette_upload[offset + component] = value;
            if skin.bone_matrices[offset + component] != value changed = true;
        }
    }

    if !changed return .UNCHANGED;
    if !write_storage_buffer(skin.gpu, *skin.bone_matrix_buffer,
                             skin_bytes(skin.palette_upload)) return .FAILED;

    for value, index: skin.palette_upload skin.bone_matrices[index] = value;

    skin.pose_version += 1;
    skin.palette_uploads += 1;
    skin.pose_dirty = true;

    return .UPLOADED;
}

// Applies animations, updates the palette and records the skinning compute into `encoder` when the
// pose changed. Without an encoder it submits a standalone pass and commits at once; with one the
// caller confirms the submitted frame with `skin_commit`, so a discarded frame retries the same
// pose. Only one recorded pose may be outstanding at a time.
skin_update :: (skin: *Skin, encoder: WGPUCommandEncoder = null) -> bool {
    if !skin.alive return false;

    if skin.pending_recording {
        log_error("OGPU: skin '%' already has a recorded pose", skin.label);
        return false;
    }

    if !skin_apply_animations(skin) return false;
    if skin_update_bones(skin) == .FAILED return false;
    if !skin.pose_dirty return true;

    if encoder {
        return skin_record_dispatch(skin, encoder);
    }

    own_encoder := wgpuDeviceCreateCommandEncoder(skin.device, null);
    if !own_encoder return false;
    defer wgpuCommandEncoderRelease(own_encoder);

    if !skin_record_dispatch(skin, own_encoder) return false;

    commands := wgpuCommandEncoderFinish(own_encoder, null);
    if !commands return false;
    defer wgpuCommandBufferRelease(commands);
    wgpuQueueSubmit(skin.gpu.queue, 1, *commands);
    skin_commit(skin);

    return true;
}

skin_recording_pending :: (skin: *Skin) -> bool {
    return skin.alive && skin.pending_recording;
}

// Confirms that the recorded pose reached the queue. Reports false without clearing dirty state
// when nothing was recorded.
skin_commit :: (skin: *Skin) -> bool {
    if !skin.alive || !skin.pending_recording return false;

    skin.pending_recording = false;
    skin.pose_dirty = false;
    skin.dispatches += 1;

    return true;
}

// Drops an unsubmitted recording. The pose stays dirty, so the next update records it again.
skin_abandon_recording :: (skin: *Skin) {
    if !skin return;

    skin.pending_recording = false;
}
