// A perspective camera node: a Transform plus projection/view matrices and a world-space frustum.
//
// The camera override refreshes the transform first (children included), then derives the view,
// world position/orientation and projection-view from the updated world matrix.

Camera_Options :: struct {
    near := 0.1;
    far := 100.0;
    fov_degrees := 45.0;
    aspect := 1.0;
}

Frustum_Plane :: struct {
    normal: Vec3;
    constant: float;
}

Camera :: struct {
    using transform: Transform;
    near: float;
    far: float;
    fov_degrees: float;
    aspect: float;
    projection_matrix: Mat4;
    view_matrix: Mat4;
    projection_view_matrix: Mat4;
    world_position: Vec3;
    world_quaternion: Quat;
    frustum: [6] Frustum_Plane;
}

// Initializes the embedded transform and a perspective projection. The camera becomes a CAMERA
// node whose owner is this Camera, so graph traversal can reach this override.
init_camera :: (camera: *Camera, options := Camera_Options.{}) {
    init_transform(*camera.transform);

    camera.transform.kind = .CAMERA;
    camera.transform.owner = camera;
    camera.near = options.near;
    camera.far = options.far;
    camera.fov_degrees = options.fov_degrees;
    camera.aspect = options.aspect;
    camera.world_quaternion = quat_identity();
    camera.projection_matrix = wm.IDENTITY;
    camera.view_matrix = wm.IDENTITY;
    camera.projection_view_matrix = wm.IDENTITY;

    update_projection_matrix(camera);
}

// Detaches and releases the transform's child list. Camera owns no other native resources.
deinit_camera :: (camera: *Camera) {
    deinit_transform(*camera.transform);
}

create_camera :: (options := Camera_Options.{}) -> camera: *Camera, success: bool {
    camera = New(Camera);

    if !camera return null, false;

    init_camera(camera, options);

    return camera, true;
}

destroy_camera :: (camera: *Camera) {
    if !camera return;

    deinit_camera(camera);
    free(camera);
}

// Stores the projection settings and rebuilds the projection matrix. FOV is in degrees.
set_perspective :: (camera: *Camera, near, far, fov_degrees, aspect: float) {
    camera.near = near;
    camera.far = far;
    camera.fov_degrees = fov_degrees;
    camera.aspect = aspect;

    update_projection_matrix(camera);
}

update_projection_matrix :: (camera: *Camera) {
    camera.projection_matrix = wm.perspective(camera.fov_degrees * (PI / 180.0),
                                              camera.aspect, camera.near, camera.far);
}

// Camera look-at reuses the transform aim with the eye/target order inverted, so the camera's
// -Z points at the target.
look_at :: (camera: *Camera, target: Vec3) {
    look_at(*camera.transform, target, true);
}

// The override path: update the transform and children first, then derive view/camera values.
update_matrix_world :: (camera: *Camera, force := false) {
    transform_update_matrix_world(*camera.transform, force);

    camera.view_matrix = wm.inverse(camera.transform.world_matrix);
    camera.world_position = wm.getTranslation(camera.transform.world_matrix);
    // Upstream assumes an unscaled camera; rotation extraction ignores scale skew.
    camera.world_quaternion = quat_from_mat4(camera.transform.world_matrix);
    camera.projection_view_matrix = wm.multiply(camera.projection_matrix, camera.view_matrix);
}

// Gribb-Hartmann extraction for WebGPU's [0, 1] clip depth: the near plane is row 3 alone.
update_frustum :: (camera: *Camera) {
    m := camera.projection_view_matrix.values;

    camera.frustum[0] = frustum_plane(m, 3, 1.0, 0, -1.0); // -x
    camera.frustum[1] = frustum_plane(m, 3, 1.0, 0, 1.0);  // +x
    camera.frustum[2] = frustum_plane(m, 3, 1.0, 1, 1.0);  // +y
    camera.frustum[3] = frustum_plane(m, 3, 1.0, 1, -1.0); // -y
    camera.frustum[4] = frustum_plane(m, 3, 1.0, 2, -1.0); // +z (far)
    camera.frustum[5] = frustum_plane(m, 2, 1.0, 2, 0.0);  // -z (near)
}

frustum_intersects_sphere :: (camera: *Camera, center: Vec3, radius: float) -> bool {
    for plane: camera.frustum {
        distance := dot_product(plane.normal, center) + plane.constant;
        if distance < -radius return false;
    }

    return true;
}

#scope_file

// A plane from `row_a * sign_a + row_b * sign_b` of a column-major matrix, normalized.
frustum_plane :: (m: [16] float, row_a: s64, sign_a: float, row_b: s64, sign_b: float) -> Frustum_Plane {
    a := Vec3.{ m[row_a], m[row_a + 4], m[row_a + 8] };
    b := Vec3.{ m[row_b], m[row_b + 4], m[row_b + 8] };
    normal := a * sign_a + b * sign_b;
    constant := m[row_a + 12] * sign_a + m[row_b + 12] * sign_b;
    length_normal := length(normal);

    if length_normal > 0.0 {
        normal = normal / length_normal;
        constant /= length_normal;
    }

    return .{ normal = normal, constant = constant };
}
