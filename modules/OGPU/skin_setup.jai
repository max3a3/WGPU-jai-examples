// Skin construction and validation helpers; module-scoped so skin.jai stays within the file limit.

SKIN_WORKGROUP_SIZE :: 64;

skin_build_nodes :: (skin: *Skin, data: *Skin_Data) -> bool {
    for ancestor: data.ancestors {
        node, ok := create_transform();
        if !ok return false;
        node.label = copy_string(ancestor.name);
        set_position(node, ancestor.position);
        set_quaternion(node, ancestor.quaternion);
        set_scale(node, ancestor.scale);
        parent := *skin.root;
        if skin.ancestors.count > 0 parent = skin.ancestors[skin.ancestors.count - 1];
        if !set_parent(node, parent) return false;
        array_add(*skin.ancestors, node);
    }

    for source: data.bones {
        node, ok := create_transform();
        if !ok return false;
        node.label = copy_string(source.name);
        array_add(*skin.bones, node);
    }

    for source, index: data.bones {
        set_position(skin.bones[index], .{ data.bind_position[index * 3],
                                           data.bind_position[index * 3 + 1],
                                           data.bind_position[index * 3 + 2] });
        set_quaternion(skin.bones[index], .{ data.bind_quaternion[index * 4],
                                             data.bind_quaternion[index * 4 + 1],
                                             data.bind_quaternion[index * 4 + 2],
                                             data.bind_quaternion[index * 4 + 3] });
        set_scale(skin.bones[index], .{ data.bind_scale[index * 3],
                                        data.bind_scale[index * 3 + 1],
                                        data.bind_scale[index * 3 + 2] });

        parent := *skin.root;
        if source.parent >= 0 parent = skin.bones[source.parent];
        if skin.ancestors.count > 0 && source.parent < 0 {
            parent = skin.ancestors[skin.ancestors.count - 1];
        }
        if !set_parent(skin.bones[index], parent) return false;
    }

    for ancestor: skin.ancestors array_add(*skin.pose_transforms, ancestor);
    for bone: skin.bones array_add(*skin.pose_transforms, bone);
    array_resize(*skin.bone_matrices, data.bones.count * 16);
    array_resize(*skin.palette_upload, data.bones.count * 16);

    return true;
}

// Authored glTF inverses when present; otherwise `inverse(root_world) * bind_bone_world` inverted.
skin_build_inverse_bind :: (skin: *Skin, data: *Skin_Data) -> bool {
    update_matrix_world(*skin.root, true);

    if data.inverse_bind.count > 0 {
        for index: 0..data.bones.count - 1 {
            matrix: Mat4;
            for component: 0..15 matrix.values[component] = data.inverse_bind[index * 16 + component];
            array_add(*skin.inverse_bind, matrix);
        }
        return true;
    }

    root_inverse := wm.inverse(skin.root.world_matrix);

    for bone, index: skin.bones {
        world := wm.multiply(root_inverse, bone.world_matrix);
        if abs(wm.determinant(world)) < 1.0e-8 {
            log_error("OGPU: skin bone % has a singular bind pose", index);
            return false;
        }
        array_add(*skin.inverse_bind, wm.inverse(world));
    }

    return true;
}

skin_build_buffers :: (skin: *Skin, gpu: *GPU_Context, data: *Skin_Data) -> bool {
    vertex_bytes := cast(u64) data.position.count * 4;

    skin.position, _ = create_storage_buffer(gpu, vertex_bytes, .Storage | .CopyDst, "skin positions");
    skin.normal, _ = create_storage_buffer(gpu, vertex_bytes, .Storage | .CopyDst, "skin normals");
    skin.weight, _ = create_storage_buffer(gpu, cast(u64) data.weight.count * 4, .Storage | .CopyDst,
                                           "skin weights");
    skin.bone_index, _ = create_storage_buffer(gpu, cast(u64) data.bone_index.count * 4, .Storage | .CopyDst,
                                               "skin bone indices");
    skin.bone_matrix_buffer, _ = create_storage_buffer(gpu, cast(u64) data.bones.count * 64,
                                                       .Storage | .CopyDst, "skin palette");
    skin.skinned_position, _ = create_storage_buffer(gpu, vertex_bytes, .Storage | .CopySrc,
                                                     "skinned positions");
    skin.skinned_normal, _ = create_storage_buffer(gpu, vertex_bytes, .Storage | .CopySrc,
                                                     "skinned normals");

    if !skin_storage_live(skin.position) || !skin_storage_live(skin.normal) || !skin_storage_live(skin.weight) ||
       !skin_storage_live(skin.bone_index) || !skin_storage_live(skin.bone_matrix_buffer) ||
       !skin_storage_live(skin.skinned_position) || !skin_storage_live(skin.skinned_normal) {
        return false;
    }

    return write_storage_buffer(gpu, *skin.position, skin_bytes(data.position)) &&
           write_storage_buffer(gpu, *skin.normal, skin_bytes(data.normal)) &&
           write_storage_buffer(gpu, *skin.weight, skin_bytes(data.weight)) &&
           write_storage_buffer(gpu, *skin.bone_index, skin_bytes(data.bone_index));
}

skin_storage_live :: (storage: Storage_Buffer) -> bool {
    return storage.buffer != null;
}

skin_record_dispatch :: (skin: *Skin, encoder: WGPUCommandEncoder) -> bool {
    pass_desc: WGPUComputePassDescriptor;
    pass := wgpuCommandEncoderBeginComputePass(encoder, *pass_desc);
    if !pass {
        log_error("OGPU: could not begin the skinning pass");
        return false;
    }

    dispatched := compute_kernel_dispatch(*skin.kernel, pass, skin.workgroups);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);

    if dispatched {
        skin.pending_recording = true;
        skin.pending_pose = skin.pose_version;
    }

    return dispatched;
}

// Byte views shared with the storage uploads.
skin_bytes :: (values: [] float) -> [] u8 {
    bytes: [] u8;
    bytes.data = cast(*u8) values.data;
    bytes.count = values.count * 4;
    return bytes;
}

skin_bytes :: (values: [] u32) -> [] u8 {
    bytes: [] u8;
    bytes.data = cast(*u8) values.data;
    bytes.count = values.count * 4;
    return bytes;
}

// Rejects malformed rigs before any GPU allocation. Every skin index lane is checked, including
// zero-weight lanes, because skin.wgsl reads all four.
skin_validate :: (data: *Skin_Data) -> bool {
    if data.position.count == 0 || data.position.count % 3 != 0 {
        log_error("OGPU: skin positions must be a nonzero multiple of three");
        return false;
    }

    vertex_count := data.position.count / 3;

    if data.normal.count != data.position.count ||
       data.weight.count != vertex_count * 4 || data.bone_index.count != vertex_count * 4 {
        log_error("OGPU: skin attributes disagree on the % vertices", vertex_count);
        return false;
    }

    if data.bones.count == 0 || data.bind_position.count != data.bones.count * 3 ||
       data.bind_quaternion.count != data.bones.count * 4 ||
       data.bind_scale.count != data.bones.count * 3 {
        log_error("OGPU: skin bind pose does not match its % bones", data.bones.count);
        return false;
    }

    if data.inverse_bind.count > 0 && data.inverse_bind.count != data.bones.count * 16 {
        log_error("OGPU: skin inverse binds need 16 values per bone, got %", data.inverse_bind.count);
        return false;
    }

    for index: data.bone_index {
        if index >= data.bones.count {
            log_error("OGPU: skin index % is outside the % bone palette", index, data.bones.count);
            return false;
        }
    }

    for bone, index: data.bones {
        if bone.parent < -1 || bone.parent >= data.bones.count {
            log_error("OGPU: skin bone % has parent %", index, bone.parent);
            return false;
        }
    }

    for start: 0..data.bones.count - 1 {
        parent := data.bones[start].parent;
        steps: s64;

        while parent >= 0 {
            if parent == start {
                log_error("OGPU: skin bone % is in a parent cycle", start);
                return false;
            }
            parent = data.bones[parent].parent;
            steps += 1;
            if steps > data.bones.count {
                log_error("OGPU: skin bone % is in a parent cycle", start);
                return false;
            }
        }
    }

    for ancestor: data.ancestors {
        if !is_finite(ancestor.position.x) || !is_finite(ancestor.position.y) ||
           !is_finite(ancestor.position.z) || !is_finite(ancestor.quaternion.x) ||
           !is_finite(ancestor.quaternion.y) || !is_finite(ancestor.quaternion.z) ||
           !is_finite(ancestor.quaternion.w) || !is_finite(ancestor.scale.x) ||
           !is_finite(ancestor.scale.y) || !is_finite(ancestor.scale.z) {
            log_error("OGPU: skin ancestor '%' has a non-finite transform", ancestor.name);
            return false;
        }
    }

    return skin_all_finite(data.position) && skin_all_finite(data.normal) && skin_all_finite(data.weight) &&
           skin_all_finite(data.bind_position) && skin_all_finite(data.bind_quaternion) &&
           skin_all_finite(data.bind_scale) && skin_all_finite(data.inverse_bind);
}

skin_all_finite :: (values: [] float) -> bool {
    for value: values {
        if !is_finite(value) {
            log_error("OGPU: skin data contains a non-finite value");
            return false;
        }
    }

    return true;
}
