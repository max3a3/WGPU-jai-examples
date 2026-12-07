// Translation, rotation and scale for `Mat4`. Values are column-major; the translation is the
// last column (`values[12..14]`).

translation :: (v: Vector3) -> Mat4 {
    out := IDENTITY;
    out.values[12] = v.x;
    out.values[13] = v.y;
    out.values[14] = v.z;

    return out;
}

// Translates `m` in its output space: equivalent to `multiply(translation(v), m)` for the
// translation part, but keeps `m`'s own basis.
translate :: (m: Mat4, v: Vector3) -> Mat4 {
    a := m.values;
    out := m;

    out.values[12] = a[0] * v.x + a[4] * v.y + a[8]  * v.z + a[12];
    out.values[13] = a[1] * v.x + a[5] * v.y + a[9]  * v.z + a[13];
    out.values[14] = a[2] * v.x + a[6] * v.y + a[10] * v.z + a[14];
    out.values[15] = a[3] * v.x + a[7] * v.y + a[11] * v.z + a[15];

    return out;
}

setTranslation :: (m: Mat4, v: Vector3) -> Mat4 {
    out := m;
    out.values[12] = v.x;
    out.values[13] = v.y;
    out.values[14] = v.z;
    out.values[15] = 1;

    return out;
}

getTranslation :: (m: Mat4) -> Vector3 {
    return .{ m.values[12], m.values[13], m.values[14] };
}

rotationX :: (angle_in_radians: float) -> Mat4 {
    c := cos(angle_in_radians);
    s := sin(angle_in_radians);
    out := IDENTITY;
    out.values[5] = c;
    out.values[6] = s;
    out.values[9] = -s;
    out.values[10] = c;

    return out;
}

rotateX :: (m: Mat4, angle_in_radians: float) -> Mat4 {
    a := m.values;
    c := cos(angle_in_radians);
    s := sin(angle_in_radians);
    out := m;

    out.values[4]  = c * a[4]  + s * a[8];
    out.values[5]  = c * a[5]  + s * a[9];
    out.values[6]  = c * a[6]  + s * a[10];
    out.values[7]  = c * a[7]  + s * a[11];
    out.values[8]  = c * a[8]  - s * a[4];
    out.values[9]  = c * a[9]  - s * a[5];
    out.values[10] = c * a[10] - s * a[6];
    out.values[11] = c * a[11] - s * a[7];

    return out;
}

rotationY :: (angle_in_radians: float) -> Mat4 {
    c := cos(angle_in_radians);
    s := sin(angle_in_radians);
    out := IDENTITY;
    out.values[0] = c;
    out.values[2] = -s;
    out.values[8] = s;
    out.values[10] = c;

    return out;
}

rotateY :: (m: Mat4, angle_in_radians: float) -> Mat4 {
    a := m.values;
    c := cos(angle_in_radians);
    s := sin(angle_in_radians);
    out := m;

    out.values[0] = c * a[0] - s * a[8];
    out.values[1] = c * a[1] - s * a[9];
    out.values[2] = c * a[2] - s * a[10];
    out.values[3] = c * a[3] - s * a[11];
    out.values[8] = c * a[8] + s * a[0];
    out.values[9] = c * a[9] + s * a[1];
    out.values[10] = c * a[10] + s * a[2];
    out.values[11] = c * a[11] + s * a[3];

    return out;
}

rotationZ :: (angle_in_radians: float) -> Mat4 {
    c := cos(angle_in_radians);
    s := sin(angle_in_radians);
    out := IDENTITY;
    out.values[0] = c;
    out.values[1] = s;
    out.values[4] = -s;
    out.values[5] = c;

    return out;
}

rotateZ :: (m: Mat4, angle_in_radians: float) -> Mat4 {
    a := m.values;
    c := cos(angle_in_radians);
    s := sin(angle_in_radians);
    out := m;

    out.values[0] = c * a[0] + s * a[4];
    out.values[1] = c * a[1] + s * a[5];
    out.values[2] = c * a[2] + s * a[6];
    out.values[3] = c * a[3] + s * a[7];
    out.values[4] = c * a[4] - s * a[0];
    out.values[5] = c * a[5] - s * a[1];
    out.values[6] = c * a[6] - s * a[2];
    out.values[7] = c * a[7] - s * a[3];

    return out;
}

// The axis is normalized first, as upstream does.
axisRotation :: (axis: Vector3, angle_in_radians: float) -> Mat4 {
    n := sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
    x := axis.x / n;
    y := axis.y / n;
    z := axis.z / n;
    x_squared := x * x;
    yy := y * y;
    zz := z * z;
    c := cos(angle_in_radians);
    s := sin(angle_in_radians);
    one_minus_cosine := 1 - c;

    out := IDENTITY;
    out.values[0]  = x_squared + (1 - x_squared) * c;
    out.values[1]  = x * y * one_minus_cosine + z * s;
    out.values[2]  = x * z * one_minus_cosine - y * s;
    out.values[4]  = x * y * one_minus_cosine - z * s;
    out.values[5]  = yy + (1 - yy) * c;
    out.values[6]  = y * z * one_minus_cosine + x * s;
    out.values[8]  = x * z * one_minus_cosine + y * s;
    out.values[9]  = y * z * one_minus_cosine - x * s;
    out.values[10] = zz + (1 - zz) * c;

    return out;
}

rotation :: (axis: Vector3, angle_in_radians: float) -> Mat4 {
    return axisRotation(axis, angle_in_radians);
}

axisRotate :: (m: Mat4, axis: Vector3, angle_in_radians: float) -> Mat4 {
    return multiply(axisRotation(axis, angle_in_radians), m);
}

scaling :: (v: Vector3) -> Mat4 {
    out := IDENTITY;
    out.values[0] = v.x;
    out.values[5] = v.y;
    out.values[10] = v.z;

    return out;
}

scale :: (m: Mat4, v: Vector3) -> Mat4 {
    a := m.values;
    out := m;

    out.values[0]  = v.x * a[0];
    out.values[1]  = v.x * a[1];
    out.values[2]  = v.x * a[2];
    out.values[3]  = v.x * a[3];
    out.values[4]  = v.y * a[4];
    out.values[5]  = v.y * a[5];
    out.values[6]  = v.y * a[6];
    out.values[7]  = v.y * a[7];
    out.values[8]  = v.z * a[8];
    out.values[9]  = v.z * a[9];
    out.values[10] = v.z * a[10];
    out.values[11] = v.z * a[11];

    return out;
}

uniformScaling :: (s: float) -> Mat4 {
    return scaling(.{ s, s, s });
}

uniformScale :: (m: Mat4, s: float) -> Mat4 {
    return scale(m, .{ s, s, s });
}

// The length of each of the first three columns.
getScaling :: (m: Mat4) -> Vector3 {
    a := m.values;

    return .{
        sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]),
        sqrt(a[4] * a[4] + a[5] * a[5] + a[6] * a[6]),
        sqrt(a[8] * a[8] + a[9] * a[9] + a[10] * a[10]),
    };
}

getAxis :: (m: Mat4, axis: s64) -> Vector3 {
    off := axis * 4;

    return .{ m.values[off], m.values[off + 1], m.values[off + 2] };
}
