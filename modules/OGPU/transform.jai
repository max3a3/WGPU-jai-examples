// A scene-graph node: local TRS, a column-major local/world matrix, and parent/child links.
//
// Upstream keeps `rotation` (Euler, YXZ) and `quaternion` in sync with mutation callbacks. Jai has
// no setters, so matrix updates pick up direct Euler edits before composing from the quaternion.
// Use the setters or sync procedures when both representations must agree immediately.

Node_Kind :: enum {
    TRANSFORM;
    CAMERA;
    MESH;
}

Transform :: struct {
    kind: Node_Kind = .TRANSFORM;
    // The concrete owner (e.g. *Camera) so traversal never assumes an embedded base at offset zero.
    owner: *void;
    label: string;
    parent: *Transform;
    children: [..] *Transform;
    visible := true;
    matrix: Mat4;
    world_matrix: Mat4;
    matrix_auto_update := true;
    world_matrix_needs_update := true;
    world_version: u64;
    structure_version: u64;
    position: Vec3;
    quaternion: Quat;
    scale: Vec3 = .{ 1, 1, 1 };
    up: Vec3 = .{ 0, 1, 0 };
    rotation: Euler_Angles;
    synced_rotation: Euler_Angles;
    // Last composed position/quaternion/scale. `trs_cached` forces the first compose.
    last_trs: [10] float;
    trs_cached: bool;
    initialized: bool;
}

// Initializes caller-owned storage. `owner` starts null; Camera sets it after its own fields.
init_transform :: (transform: *Transform) {
    transform.* = .{};
    transform.matrix = wm.IDENTITY;
    transform.world_matrix = wm.IDENTITY;
    transform.quaternion = quat_identity();
    transform.trs_cached = false;
    transform.initialized = true;
}

// Detaches the node, releases its child list, and leaves the children parentless. The node value
// itself is not freed, so embedded bases and stack nodes release the same way.
deinit_transform :: (transform: *Transform) {
    if !transform.initialized return;

    set_parent(transform, null);

    for child: transform.children {
        child.parent = null;
        child.world_matrix_needs_update = true;
    }

    array_reset(*transform.children);
    if transform.label.count free(transform.label);
    transform.kind = .TRANSFORM;
    transform.owner = null;
    transform.initialized = false;
}

// Allocates a standalone node with a stable address for scene links.
create_transform :: () -> transform: *Transform, success: bool {
    transform = New(Transform);

    if !transform return null, false;

    init_transform(transform);

    return transform, true;
}

// Detaches and frees a node created by `create_transform`. Embedded nodes use `deinit_transform`.
destroy_transform :: (transform: *Transform) {
    if !transform return;

    deinit_transform(transform);
    free(transform);
}

// Links `child` under `parent`, or detaches it when `parent` is null. Rejects cycles and
// duplicate links, marks the world matrix dirty, and bumps the structure version on the affected
// ancestor chains.
set_parent :: (child: *Transform, parent: *Transform) -> bool {
    if !child || !child.initialized return false;

    if parent && !parent.initialized {
        log_error("OGPU: set_parent needs an initialized parent");
        return false;
    }

    node := parent;

    while node {
        if node == child {
            log_error("OGPU: set_parent would create a cycle");
            return false;
        }

        node = node.parent;
    }

    if child.parent == parent {
        transform_attach(parent, child);
        return true;
    }

    if child.parent {
        old_parent := child.parent;
        array_ordered_remove_by_value(*old_parent.children, child);
        transform_mark_structure_changed(old_parent);
    }

    child.parent = parent;
    child.world_matrix_needs_update = true;
    transform_attach(parent, child);

    return true;
}

// Replaces `transform`'s local rotation with Euler angles in radians and derives the quaternion.
set_rotation :: (transform: *Transform, rotation: Euler_Angles) {
    transform.rotation = rotation;
    sync_quaternion_from_rotation(transform);
}

set_rotation :: (transform: *Transform, x, y, z: float) {
    set_rotation(transform, Euler_Angles.{ x, y, z });
}

// Replaces the quaternion and derives the Euler angles.
set_quaternion :: (transform: *Transform, quaternion: Quat) {
    transform.quaternion = quaternion;
    sync_rotation_from_quaternion(transform);
}

// Euler → Quat direction after writing `rotation` fields directly.
sync_quaternion_from_rotation :: (transform: *Transform) {
    transform.quaternion = quat_from_euler_yxz(transform.rotation.x, transform.rotation.y,
                                                transform.rotation.z);
    transform.synced_rotation = transform.rotation;
}

// Quat → Euler direction after writing `quaternion` fields directly.
sync_rotation_from_quaternion :: (transform: *Transform) {
    transform.rotation = euler_from_quat_yxz(transform.quaternion);
    transform.synced_rotation = transform.rotation;
}

set_position :: (transform: *Transform, position: Vec3) {
    transform.position = position;
}

set_scale :: (transform: *Transform, scale: Vec3) {
    transform.scale = scale;
}

rotate_x :: (transform: *Transform, angle: float) {
    sync_pending_rotation(transform);
    transform.quaternion = quat_rotate_x(transform.quaternion, angle);
    sync_rotation_from_quaternion(transform);
}

rotate_y :: (transform: *Transform, angle: float) {
    sync_pending_rotation(transform);
    transform.quaternion = quat_rotate_y(transform.quaternion, angle);
    sync_rotation_from_quaternion(transform);
}

rotate_z :: (transform: *Transform, angle: float) {
    sync_pending_rotation(transform);
    transform.quaternion = quat_rotate_z(transform.quaternion, angle);
    sync_rotation_from_quaternion(transform);
}

get_euler :: (transform: *Transform) -> Euler_Angles {
    return euler_from_quat_yxz(transform.quaternion);
}

// Composes the local matrix only when position, quaternion or scale changed.
update_matrix :: (transform: *Transform) {
    sync_pending_rotation(transform);
    cached := transform.last_trs;

    if transform.trs_cached &&
       cached[0] == transform.position.x && cached[1] == transform.position.y &&
       cached[2] == transform.position.z &&
       cached[3] == transform.quaternion.x && cached[4] == transform.quaternion.y &&
       cached[5] == transform.quaternion.z && cached[6] == transform.quaternion.w &&
       cached[7] == transform.scale.x && cached[8] == transform.scale.y &&
       cached[9] == transform.scale.z return;

    cached[0] = transform.position.x;
    cached[1] = transform.position.y;
    cached[2] = transform.position.z;
    cached[3] = transform.quaternion.x;
    cached[4] = transform.quaternion.y;
    cached[5] = transform.quaternion.z;
    cached[6] = transform.quaternion.w;
    cached[7] = transform.scale.x;
    cached[8] = transform.scale.y;
    cached[9] = transform.scale.z;
    transform.last_trs = cached;
    transform.trs_cached = true;

    transform.matrix = mat4_compose(transform.position, transform.quaternion, transform.scale);
    transform.world_matrix_needs_update = true;
}

// Updates this node and its descendants. `update_matrix_world` dispatches derived-node overrides.
transform_update_matrix_world :: (transform: *Transform, force: bool) {
    if transform.matrix_auto_update update_matrix(transform);

    if transform.world_matrix_needs_update || force {
        if transform.parent {
            transform.world_matrix = wm.multiply(transform.parent.world_matrix, transform.matrix);
        } else {
            transform.world_matrix = transform.matrix;
        }

        transform.world_matrix_needs_update = false;
        transform.world_version += 1;
        force = true;
    }

    for child: transform.children update_matrix_world(child, force);
}

// Aim +Z at `target`; `invert` aims +Z at `transform.position` from `target` (the camera case).
look_at :: (transform: *Transform, target: Vec3, invert := false) {
    aim: Mat4;

    if invert {
        aim = mat4_aim(target, transform.position, transform.up);
    } else {
        aim = mat4_aim(transform.position, target, transform.up);
    }

    set_quaternion(transform, quat_from_mat4(aim));
}

// Writes the local matrix back into position/quaternion/scale, matching upstream decompose.
decompose :: (transform: *Transform) {
    m := transform.matrix.values;

    sx := length(.{ m[0], m[1], m[2] });
    sy := length(.{ m[4], m[5], m[6] });
    sz := length(.{ m[8], m[9], m[10] });

    if wm.determinant(transform.matrix) < 0.0 sx = -sx;

    transform.position = .{ m[12], m[13], m[14] };
    transform.scale = .{ sx, sy, sz };

    rotation := transform.matrix;

    inv_sx := 1.0 / sx;
    inv_sy := 1.0 / sy;
    inv_sz := 1.0 / sz;

    rotation.values[0] *= inv_sx;
    rotation.values[1] *= inv_sx;
    rotation.values[2] *= inv_sx;
    rotation.values[4] *= inv_sy;
    rotation.values[5] *= inv_sy;
    rotation.values[6] *= inv_sy;
    rotation.values[8] *= inv_sz;
    rotation.values[9] *= inv_sz;
    rotation.values[10] *= inv_sz;

    transform.quaternion = quat_from_mat4(rotation);
    sync_rotation_from_quaternion(transform);
}

#scope_file

sync_pending_rotation :: (transform: *Transform) {
    rotation := transform.rotation;
    synced := transform.synced_rotation;
    if rotation.x != synced.x || rotation.y != synced.y || rotation.z != synced.z {
        sync_quaternion_from_rotation(transform);
    }
}

transform_has_child :: (transform: *Transform, child: *Transform) -> bool {
    for existing: transform.children {
        if existing == child return true;
    }

    return false;
}

// Appends a link once; a null parent needs none.
transform_attach :: (parent, child: *Transform) {
    if !parent || transform_has_child(parent, child) return;

    array_add(*parent.children, child);
    transform_mark_structure_changed(parent);
}

// Bumps the version on the changed parent and every ancestor, matching upstream `_structureChanged`.
transform_mark_structure_changed :: (transform: *Transform) {
    node := transform;

    while node {
        node.structure_version += 1;
        node = node.parent;
    }
}
