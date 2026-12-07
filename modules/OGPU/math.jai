// Numeric helpers the scene graph needs on top of WGPU_Matrix and Math.
//
// WGPU_Matrix supplies the verified column-major 4x4 operations. This file adds the pieces OGPU
// uses from its own math layer: quaternion/Euler conversion (YXZ), TRS composition, aim, normal
// matrices and the padded 12-float Mat3 that matches WGSL's mat3x3f layout.

wm :: #import "WGPU_Matrix";

Mat4 :: wm.Mat4;
Vec3 :: Vector3;
Vec4 :: Vector4;
Quat :: Quaternion;

// Euler angles in radians with the upstream's fixed YXZ order.
Euler_Angles :: struct {
    x: float;
    y: float;
    z: float;
}

// Three column-major columns, each padded to a vec4 so the 48 bytes upload as WGSL mat3x3f.
Mat3 :: struct {
    x: Vec4;
    y: Vec4;
    z: Vec4;
}

quat_identity :: () -> Quat {
    return .{};
}

// wgpu-matrix `quat.fromEuler(x, y, z, 'yxz')`.
quat_from_euler_yxz :: (x, y, z: float) -> Quat {
    x_half := x * 0.5;
    y_half := y * 0.5;
    z_half := z * 0.5;

    sx := sin(x_half);
    cx := cos(x_half);
    sy := sin(y_half);
    cy := cos(y_half);
    sz := sin(z_half);
    cz := cos(z_half);

    return .{
        x = sx * cy * cz + cx * sy * sz,
        y = cx * sy * cz - sx * cy * sz,
        z = cx * cy * sz - sx * sy * cz,
        w = cx * cy * cz + sx * sy * sz,
    };
}

// wgpu-matrix `quat.fromMat`. `m` is column-major and its upper 3x3 must be a pure rotation.
quat_from_mat4 :: (m: Mat4) -> Quat {
    v := m.values;
    trace := v[0] + v[5] + v[10];

    if trace > 0.0 {
        root := sqrt(trace + 1.0);
        inv_root := 0.5 / root;

        return .{
            x = (v[6] - v[9]) * inv_root,
            y = (v[8] - v[2]) * inv_root,
            z = (v[1] - v[4]) * inv_root,
            w = 0.5 * root,
        };
    }

    i: s64;

    if v[5] > v[0] i = 1;
    if v[10] > v[i * 4 + i] i = 2;

    j := (i + 1) % 3;
    k := (i + 2) % 3;
    root := sqrt(v[i * 4 + i] - v[j * 4 + j] - v[k * 4 + k] + 1.0);
    inv_root := 0.5 / root;

    q: Quat;
    q.component[i] = 0.5 * root;
    q.w = (v[j * 4 + k] - v[k * 4 + j]) * inv_root;
    q.component[j] = (v[j * 4 + i] + v[i * 4 + j]) * inv_root;
    q.component[k] = (v[k * 4 + i] + v[i * 4 + k]) * inv_root;

    return q;
}

// The rotation part of a composed TRS matrix.
quat_to_mat4 :: (q: Quat) -> Mat4 {
    return mat4_compose(.{}, q, .{ 1, 1, 1 });
}

// EulerUtils YXZ extraction from the upper 3x3 of a pure rotation, matching upstream.
euler_from_mat4_yxz :: (m: Mat4) -> Euler_Angles {
    v := m.values;
    e: Euler_Angles;

    e.x = asin(clamp_unit(-v[9]));

    if abs(v[9]) < 0.99999 {
        e.y = atan2(v[8], v[10]);
        e.z = atan2(v[1], v[5]);
    } else {
        e.y = atan2(-v[2], v[0]);
        e.z = 0.0;
    }

    return e;
}

euler_from_quat_yxz :: (q: Quat) -> Euler_Angles {
    return euler_from_mat4_yxz(quat_to_mat4(q));
}

// wgpu-matrix `quat.rotateX/Y/Z`: apply an axis rotation to an existing quaternion.
quat_rotate_x :: (q: Quat, angle: float) -> Quat {
    half := angle * 0.5;
    bx := sin(half);
    bw := cos(half);

    return .{
        x = q.x * bw + q.w * bx,
        y = q.y * bw + q.z * bx,
        z = q.z * bw - q.y * bx,
        w = q.w * bw - q.x * bx,
    };
}

quat_rotate_y :: (q: Quat, angle: float) -> Quat {
    half := angle * 0.5;
    by := sin(half);
    bw := cos(half);

    return .{
        x = q.x * bw - q.z * by,
        y = q.y * bw + q.w * by,
        z = q.z * bw + q.x * by,
        w = q.w * bw - q.y * by,
    };
}

quat_rotate_z :: (q: Quat, angle: float) -> Quat {
    half := angle * 0.5;
    bz := sin(half);
    bw := cos(half);

    return .{
        x = q.x * bw + q.y * bz,
        y = q.y * bw - q.x * bz,
        z = q.z * bw + q.w * bz,
        w = q.w * bw - q.z * bz,
    };
}

// glTF-Transform's compose, column-major: T * R * S.
mat4_compose :: (position: Vec3, q: Quat, scale: Vec3) -> Mat4 {
    x := q.x;
    y := q.y;
    z := q.z;
    w := q.w;

    qx2 := x + x;
    qy2 := y + y;
    qz2 := z + z;

    qxx := x * qx2;
    qxy := x * qy2;
    qxz := x * qz2;
    qyy := y * qy2;
    qyz := y * qz2;
    qzz := z * qz2;
    qwx := w * qx2;
    qwy := w * qy2;
    qwz := w * qz2;

    return Mat4.{
        values = float.[
            (1.0 - (qyy + qzz)) * scale.x, (qxy + qwz) * scale.x, (qxz - qwy) * scale.x, 0,
            (qxy - qwz) * scale.y, (1.0 - (qxx + qzz)) * scale.y, (qyz + qwx) * scale.y, 0,
            (qxz + qwy) * scale.z, (qyz - qwx) * scale.z, (1.0 - (qxx + qyy)) * scale.z, 0,
            position.x, position.y, position.z, 1,
        ],
    };
}

// Object-orientation matrix aiming +Z from `position` at `target`.
mat4_aim :: (position, target, up: Vec3) -> Mat4 {
    z := normalize(target - position);
    x := normalize(cross_product(up, z));
    y := normalize(cross_product(z, x));

    return Mat4.{
        values = float.[
            x.x, x.y, x.z, 0,
            y.x, y.y, y.z, 0,
            z.x, z.y, z.z, 0,
            position.x, position.y, position.z, 1,
        ],
    };
}

// The largest upper-3x3 column length, used to scale a bounding-sphere radius.
mat4_max_scale_on_axis :: (m: Mat4) -> float {
    scaling := wm.getScaling(m);

    return max(scaling.x, max(scaling.y, scaling.z));
}

mat4_transform_point :: (m: Mat4, p: Vec3) -> Vec3 {
    v := m.values;

    return .{
        v[0] * p.x + v[4] * p.y + v[8] * p.z + v[12],
        v[1] * p.x + v[5] * p.y + v[9] * p.z + v[13],
        v[2] * p.x + v[6] * p.y + v[10] * p.z + v[14],
    };
}

// The adjugate of the upper 3x3 as three padded columns. This is the world-space normal
// transform used by the engine's object block; it handles non-uniform scale and inherited shear.
mat3_world_normal :: (m: Mat4) -> Mat3 {
    x := wm.getAxis(m, 0);
    y := wm.getAxis(m, 1);
    z := wm.getAxis(m, 2);

    return .{
        x = padded_column(cross_product(y, z)),
        y = padded_column(cross_product(z, x)),
        z = padded_column(cross_product(x, y)),
    };
}

mat3_mul_vector :: (m: Mat3, v: Vec3) -> Vec3 {
    return .{
        m.x.x * v.x + m.y.x * v.y + m.z.x * v.z,
        m.x.y * v.x + m.y.y * v.y + m.z.y * v.z,
        m.x.z * v.x + m.y.z * v.y + m.z.z * v.z,
    };
}

#scope_file

clamp_unit :: (value: float) -> float {
    if value < -1.0 return -1.0;
    if value > 1.0 return 1.0;

    return value;
}

padded_column :: (v: Vec3) -> Vec4 {
    return .{ x = v.x, y = v.y, z = v.z, w = 0 };
}
