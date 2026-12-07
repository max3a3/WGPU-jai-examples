// Camera projections and view matrices. All of them look down -z in view space.

// WebGPU perspective: the near plane maps to clip depth 0 and the far plane to 1. `z_far` may be
// an infinity, in which case depth still ranges over 0..1.
perspective :: (field_of_view_y_in_radians: float, aspect: float, z_near: float, z_far: float) -> Mat4 {
    f := tan(PI * 0.5 - 0.5 * field_of_view_y_in_radians);

    out := Mat4.{};
    out.values[0] = f / aspect;
    out.values[5] = f;
    out.values[11] = -1;

    if is_finite(z_far) {
        range_inv := 1.0 / (z_near - z_far);
        out.values[10] = z_far * range_inv;
        out.values[14] = z_far * z_near * range_inv;
    } else {
        out.values[10] = -1;
        out.values[14] = -z_near;
    }

    return out;
}

// Reverse-Z: near maps to 1 and far to 0.
perspectiveReverseZ :: (field_of_view_y_in_radians: float, aspect: float, z_near: float, z_far := FLOAT32_INFINITY) -> Mat4 {
    f := 1.0 / tan(0.5 * field_of_view_y_in_radians);

    out := Mat4.{};
    out.values[0] = f / aspect;
    out.values[5] = f;
    out.values[11] = -1;

    if z_far == FLOAT32_INFINITY {
        out.values[10] = 0;
        out.values[14] = z_near;
    } else {
        range_inv := 1.0 / (z_far - z_near);
        out.values[10] = z_near * range_inv;
        out.values[14] = z_far * z_near * range_inv;
    }

    return out;
}

ortho :: (left, right, bottom, top, near, far: float) -> Mat4 {
    out := Mat4.{};
    out.values[0] = 2.0 / (right - left);
    out.values[5] = 2.0 / (top - bottom);
    out.values[10] = 1.0 / (near - far);
    out.values[12] = (right + left) / (left - right);
    out.values[13] = (top + bottom) / (bottom - top);
    out.values[14] = near / (near - far);
    out.values[15] = 1;

    return out;
}

frustum :: (left, right, bottom, top, near, far: float) -> Mat4 {
    dx := right - left;
    dy := top - bottom;
    dz := near - far;

    out := Mat4.{};
    out.values[0] = 2 * near / dx;
    out.values[5] = 2 * near / dy;
    out.values[8] = (left + right) / dx;
    out.values[9] = (top + bottom) / dy;
    out.values[10] = far / dz;
    out.values[11] = -1;
    out.values[14] = near * far / dz;

    return out;
}

frustumReverseZ :: (left, right, bottom, top, near: float, far := FLOAT32_INFINITY) -> Mat4 {
    dx := right - left;
    dy := top - bottom;

    out := Mat4.{};
    out.values[0] = 2 * near / dx;
    out.values[5] = 2 * near / dy;
    out.values[8] = (left + right) / dx;
    out.values[9] = (top + bottom) / dy;
    out.values[11] = -1;

    if far == FLOAT32_INFINITY {
        out.values[10] = 0;
        out.values[14] = near;
    } else {
        range_inv := 1.0 / (far - near);
        out.values[10] = near * range_inv;
        out.values[14] = far * near * range_inv;
    }

    return out;
}

// A right-handed view matrix: the camera sits at `eye` and looks down -z towards `target`. `up`
// fixes the roll and must not be parallel to the view direction.
lookAt :: (eye, target, up: Vector3) -> Mat4 {
    z_axis := normalize(eye - target);
    x_axis := normalize(cross(up, z_axis));
    y_axis := normalize(cross(z_axis, x_axis));

    out := Mat4.{};
    out.values[0] = x_axis.x;
    out.values[1] = y_axis.x;
    out.values[2] = z_axis.x;
    out.values[4] = x_axis.y;
    out.values[5] = y_axis.y;
    out.values[6] = z_axis.y;
    out.values[8] = x_axis.z;
    out.values[9] = y_axis.z;
    out.values[10] = z_axis.z;
    out.values[12] = -dot(x_axis, eye);
    out.values[13] = -dot(y_axis, eye);
    out.values[14] = -dot(z_axis, eye);
    out.values[15] = 1;

    return out;
}
